#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <curl/curl.h>

#define MEMORY_FILE "memory.txt"
#define BUFFER_SIZE 4096

#define LLM_URL  "http://127.0.0.1:8080/v1/chat/completions"
#define LLM_MODEL "llama"

// how many past messages we keep in memory (user + assistant)
#define MAX_MESSAGES 40
#define MAX_MESSAGE_LEN 1024

// --------- utility: trim ----------

void trim_newline(char *s) {
    size_t len = strlen(s);
    if (len > 0 && s[len - 1] == '\n') s[len - 1] = '\0';
}

// --------- text memory helpers ----------

void print_memory() {
    FILE *fp = fopen(MEMORY_FILE, "r");
    if (!fp) {
        printf("No previous memory found. Starting new conversation.\n\n");
        return;
    }

    printf("=== Previous conversation ===\n");
    char line[BUFFER_SIZE];
    while (fgets(line, sizeof(line), fp) != NULL) {
        printf("%s", line);
    }
    printf("=== End of previous conversation ===\n\n");
    fclose(fp);
}

void append_turns_to_memory(const char *user_text, const char *assistant_text) {
    FILE *fp = fopen(MEMORY_FILE, "a");
    if (!fp) {
        fprintf(stderr, "Error: could not open %s for writing.\n", MEMORY_FILE);
        return;
    }

    fprintf(fp, "User: %s\n", user_text);
    fprintf(fp, "Bot : %s\n", assistant_text);
    fprintf(fp, "----------------------------------------\n");
    fclose(fp);
}

// --------- in-memory chat history ----------

typedef struct {
    char role[16];                 // "user" or "assistant"
    char content[MAX_MESSAGE_LEN]; // message text
} Message;

Message messages[MAX_MESSAGES];
int message_count = 0;

void add_message(const char *role, const char *content) {
    if (message_count >= MAX_MESSAGES) {
        // simple sliding window: drop oldest message
        memmove(&messages[0], &messages[1],
                sizeof(Message) * (MAX_MESSAGES - 1));
        message_count = MAX_MESSAGES - 1;
    }
    strncpy(messages[message_count].role, role,
            sizeof(messages[message_count].role) - 1);
    messages[message_count].role[sizeof(messages[message_count].role) - 1] = '\0';

    strncpy(messages[message_count].content, content,
            sizeof(messages[message_count].content) - 1);
    messages[message_count].content[sizeof(messages[message_count].content) - 1] = '\0';

    message_count++;
}

// very simple escaping: replace " with ' to avoid breaking JSON
void sanitize_for_json(char *dst, size_t dst_size, const char *src) {
    size_t j = 0;
    for (size_t i = 0; src[i] != '\0' && j + 1 < dst_size; ++i) {
        char c = src[i];
        if (c == '\"') {
            if (j + 1 < dst_size) dst[j++] = '\'';
        } else if (c == '\\') {
            if (j + 1 < dst_size) dst[j++] = '/';
        } else if (c == '\n' || c == '\r') {
            if (j + 1 < dst_size) dst[j++] = ' ';
        } else {
            dst[j++] = c;
        }
    }
    dst[j] = '\0';
}

// Build JSON messages array from in-memory history and current user message
void build_messages_json(char *out, size_t out_size,
                         const char *current_user_message) {
    char buffer[BUFFER_SIZE];
    size_t offset = 0;

    offset += snprintf(out + offset, out_size - offset, "[");

    // include existing messages from history
    for (int i = 0; i < message_count; i++) {
        char safe_content[MAX_MESSAGE_LEN];
        sanitize_for_json(safe_content, sizeof(safe_content),
                          messages[i].content);

        offset += snprintf(out + offset, out_size - offset,
                           "{\"role\":\"%s\",\"content\":\"%s\"},",
                           messages[i].role, safe_content);

        if (offset >= out_size) break;
    }

    // add the current user message at the end
    char safe_current[MAX_MESSAGE_LEN];
    sanitize_for_json(safe_current, sizeof(safe_current),
                      current_user_message);

    offset += snprintf(out + offset, out_size - offset,
                       "{\"role\":\"user\",\"content\":\"%s\"}",
                       safe_current);

    offset += snprintf(out + offset, out_size - offset, "]");

    if (offset >= out_size) {
        out[out_size - 1] = '\0';
    }
}

// --------- libcurl write callback ----------

struct memory_chunk {
    char *data;
    size_t size;
};

static size_t write_callback(void *contents, size_t size, size_t nmemb,
                             void *userp) {
    size_t realsize = size * nmemb;
    struct memory_chunk *mem = (struct memory_chunk *)userp;

    char *ptr = realloc(mem->data, mem->size + realsize + 1);
    if (ptr == NULL) return 0;

    mem->data = ptr;
    memcpy(&(mem->data[mem->size]), contents, realsize);
    mem->size += realsize;
    mem->data[mem->size] = '\0';
    return realsize;
}

// --------- call external LLM with history -----------

int call_llm(const char *user_input, char *out_response, size_t out_size) {
    CURL *curl;
    CURLcode res;

    struct memory_chunk chunk;
    chunk.data = malloc(1);
    chunk.size = 0;

    curl = curl_easy_init();
    if (!curl) {
        fprintf(stderr, "curl_easy_init() failed\n");
        free(chunk.data);
        return 0;
    }

    // build messages JSON array from history + current user
    char messages_json[BUFFER_SIZE * 2];
    build_messages_json(messages_json, sizeof(messages_json), user_input);

    char json_body[BUFFER_SIZE * 3];
    snprintf(json_body, sizeof(json_body),
             "{"
             "\"model\":\"%s\","
             "\"messages\":%s,"
             "\"max_tokens\":256"
             "}",
             LLM_MODEL, messages_json);

    struct curl_slist *headers = NULL;
    headers = curl_slist_append(headers, "Content-Type: application/json");

    curl_easy_setopt(curl, CURLOPT_URL, LLM_URL);
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, json_body);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_callback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, (void *)&chunk);

    res = curl_easy_perform(curl);
    if (res != CURLE_OK) {
        fprintf(stderr, "curl_easy_perform() failed: %s\n",
                curl_easy_strerror(res));
        curl_easy_cleanup(curl);
        curl_slist_free_all(headers);
        free(chunk.data);
        return 0;
    }

    char *p = strstr(chunk.data, "\"content\"");
    if (!p) {
        fprintf(stderr, "Could not find content in LLM response.\n");
        curl_easy_cleanup(curl);
        curl_slist_free_all(headers);
        free(chunk.data);
        return 0;
    }
    p = strchr(p, ':');
    if (!p) {
        fprintf(stderr, "Malformed content field.\n");
        curl_easy_cleanup(curl);
        curl_slist_free_all(headers);
        free(chunk.data);
        return 0;
    }
    p++;
    while (*p && (*p == ' ' || *p == '\"')) p++;

    char *q = p;
    size_t i = 0;
    while (*q && *q != '\"' && i + 1 < out_size) {
        out_response[i++] = *q++;
    }
    out_response[i] = '\0';

    curl_easy_cleanup(curl);
    curl_slist_free_all(headers);
    free(chunk.data);

    return 1;
}

// --------- main ----------

int main(void) {
    char input[BUFFER_SIZE];
    char response[BUFFER_SIZE];

    print_memory();
    printf("Chat Agent with external LLM (type 'exit' to quit)\n");

    if (curl_global_init(CURL_GLOBAL_DEFAULT) != 0) {
        fprintf(stderr, "curl_global_init failed\n");
        return 1;
    }

    while (1) {
        printf("\nYou: ");
        fflush(stdout);

        if (!fgets(input, sizeof(input), stdin)) {
            printf("\nInput error or EOF. Exiting.\n");
            break;
        }
        if (strcmp(input, "\n") == 0) continue;
        trim_newline(input);

        if (strcmp(input, "exit") == 0) {
            printf("Bot: Bye! Conversation saved in '%s'.\n", MEMORY_FILE);
            break;
        }

        // Add current user message to history (so it goes in messages[] and file)
        add_message("user", input);

        if (!call_llm(input, response, sizeof(response))) {
            snprintf(response, sizeof(response),
                     "Error calling LLM backend.");
        }

        printf("Bot: %s\n", response);

        // Add assistant reply to history and log to file
        add_message("assistant", response);
        append_turns_to_memory(input, response);
    }

    curl_global_cleanup();
    return 0;
}