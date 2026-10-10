#include "lab_wifi_config.h"

#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <netdb.h>
#include <unistd.h>

#include "esp_check.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "led_strip.h"
#include "nvs_flash.h"

#include "modules/audio_capture/audio_capture.h"

static const char *TAG = "audio_rerecord";

#define SAMPLE_RATE_HZ 16000
#define BITS_PER_SAMPLE 16
#define CHANNEL_COUNT 1
#define DMA_FRAME_COUNT 256
#define WIFI_CONNECTED_BIT BIT0
#define WIFI_WAIT_TIMEOUT_MS 30000
#define LINE_BUFFER_SIZE 256
#define SAMPLE_ID_SIZE 64
#define HOST_SIZE 64
#define CAPTURE_TASK_STACK_SIZE 6144
#define CAPTURE_TASK_PRIORITY 5
#define MAX_START_DELAY_MS 5000
#define RGB_LED_GPIO 48
#define RGB_LED_COUNT 1
#define RECORDING_LED_BRIGHTNESS 24

#define WIFI_SSID SENSOR_NODE_LAB_WIFI_SSID
#define WIFI_PASSWORD SENSOR_NODE_LAB_WIFI_PASSWORD

typedef struct __attribute__((packed)) {
    char magic[4];
    uint32_t sample_rate;
    uint16_t channels;
    uint16_t bits_per_sample;
    uint32_t sample_count;
} pcm_clip_header_t;

typedef enum {
    REC_STATE_IDLE = 0,
    REC_STATE_ARMED,
    REC_STATE_RECORDING,
} rec_state_t;

typedef struct {
    char sample_id[SAMPLE_ID_SIZE];
    char server_host[HOST_SIZE];
    uint32_t sample_count;
    uint16_t server_port;
    uint16_t start_delay_ms;
    int socket_fd;
    volatile bool stop_requested;
} recording_session_t;

typedef struct {
    char sample_id[SAMPLE_ID_SIZE];
    char server_host[HOST_SIZE];
    uint32_t sample_count;
    uint16_t server_port;
} arm_command_t;

static EventGroupHandle_t s_wifi_event_group;
static SemaphoreHandle_t s_session_mutex;
static audio_capture_t s_audio_capture;
static led_strip_handle_t s_led_strip;
static TaskHandle_t s_capture_task;
static rec_state_t s_state = REC_STATE_IDLE;
static recording_session_t s_session;

static void print_kv_line(const char *line)
{
    printf("%s\n", line);
    fflush(stdout);
}

static void print_ready_banner(void)
{
    printf(
        "REC_READY sample_rate=%d channels=%d bits_per_sample=%d protocol=1\n",
        SAMPLE_RATE_HZ,
        CHANNEL_COUNT,
        BITS_PER_SAMPLE);
    fflush(stdout);
}

static void print_error(const char *sample_id, const char *reason)
{
    printf(
        "REC_ERROR sample_id=%s reason=%s\n",
        sample_id != NULL ? sample_id : "unknown",
        reason != NULL ? reason : "unknown");
    fflush(stdout);
}

static void print_aborted(const char *sample_id, const char *reason)
{
    printf(
        "REC_ABORTED sample_id=%s reason=%s\n",
        sample_id != NULL ? sample_id : "unknown",
        reason != NULL ? reason : "unknown");
    fflush(stdout);
}

static void set_led(bool on)
{
    uint8_t brightness = on ? RECORDING_LED_BRIGHTNESS : 0;

    ESP_ERROR_CHECK(led_strip_set_pixel(s_led_strip, 0, brightness, brightness, brightness));
    ESP_ERROR_CHECK(led_strip_refresh(s_led_strip));
}

static void init_led(void)
{
    led_strip_config_t strip_config = {
        .strip_gpio_num = RGB_LED_GPIO,
        .max_leds = RGB_LED_COUNT,
    };
    led_strip_rmt_config_t rmt_config = {
        .resolution_hz = 10 * 1000 * 1000,
        .flags.with_dma = false,
    };

    ESP_ERROR_CHECK(led_strip_new_rmt_device(&strip_config, &rmt_config, &s_led_strip));
    set_led(false);
}

static void wifi_event_handler(
    void *arg,
    esp_event_base_t event_base,
    int32_t event_id,
    void *event_data)
{
    (void) arg;
    (void) event_data;

    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        ESP_LOGI(TAG, "Wi-Fi started, attempting connection");
        esp_wifi_connect();
        return;
    }

    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        xEventGroupClearBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
        ESP_LOGW(TAG, "Wi-Fi disconnected, reconnecting");
        esp_wifi_connect();
        return;
    }

    if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *) event_data;

        ESP_LOGI(TAG, "Wi-Fi connected, IP=" IPSTR, IP2STR(&event->ip_info.ip));
        xEventGroupSetBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
    }
}

static void init_wifi(void)
{
    wifi_init_config_t wifi_init_cfg = WIFI_INIT_CONFIG_DEFAULT();
    wifi_config_t wifi_cfg = {
        .sta = {
            .scan_method = WIFI_ALL_CHANNEL_SCAN,
            .failure_retry_cnt = 5,
        },
    };

    memcpy(wifi_cfg.sta.ssid, WIFI_SSID, sizeof(WIFI_SSID));
    memcpy(wifi_cfg.sta.password, WIFI_PASSWORD, sizeof(WIFI_PASSWORD));

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    s_wifi_event_group = xEventGroupCreate();
    ESP_ERROR_CHECK(s_wifi_event_group != NULL ? ESP_OK : ESP_ERR_NO_MEM);

    ESP_ERROR_CHECK(esp_wifi_init(&wifi_init_cfg));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_cfg));
    ESP_ERROR_CHECK(esp_wifi_start());
}

static bool wait_for_wifi_connection(TickType_t timeout_ticks)
{
    EventBits_t bits = xEventGroupWaitBits(
        s_wifi_event_group,
        WIFI_CONNECTED_BIT,
        pdFALSE,
        pdFALSE,
        timeout_ticks);

    return (bits & WIFI_CONNECTED_BIT) != 0;
}

static int connect_to_server(const char *host, uint16_t port)
{
    struct addrinfo hints = {
        .ai_family = AF_UNSPEC,
        .ai_socktype = SOCK_STREAM,
    };
    struct addrinfo *address_info = NULL;
    char port_string[8];
    int socket_fd = -1;

    snprintf(port_string, sizeof(port_string), "%u", (unsigned) port);
    if (getaddrinfo(host, port_string, &hints, &address_info) != 0 || address_info == NULL) {
        ESP_LOGE(TAG, "getaddrinfo failed for %s:%s", host, port_string);
        return -1;
    }

    for (const struct addrinfo *candidate = address_info; candidate != NULL; candidate = candidate->ai_next) {
        socket_fd = socket(candidate->ai_family, candidate->ai_socktype, candidate->ai_protocol);
        if (socket_fd < 0) {
            continue;
        }

        if (connect(socket_fd, candidate->ai_addr, candidate->ai_addrlen) == 0) {
            break;
        }

        close(socket_fd);
        socket_fd = -1;
    }

    freeaddrinfo(address_info);
    return socket_fd;
}

static bool send_all(int socket_fd, const void *data, size_t length)
{
    const uint8_t *cursor = (const uint8_t *) data;
    size_t total_sent = 0;

    while (total_sent < length) {
        ssize_t sent = send(socket_fd, cursor + total_sent, length - total_sent, 0);
        if (sent < 0) {
            ESP_LOGE(TAG, "Socket send failed: errno=%d", errno);
            return false;
        }

        total_sent += (size_t) sent;
    }

    return true;
}

static void reset_session_locked(void)
{
    if (s_session.socket_fd >= 0) {
        shutdown(s_session.socket_fd, SHUT_RDWR);
        close(s_session.socket_fd);
    }

    memset(&s_session, 0, sizeof(s_session));
    s_session.socket_fd = -1;
    s_capture_task = NULL;
    s_state = REC_STATE_IDLE;
}

static bool next_non_empty_line(char *line, size_t line_size)
{
    size_t length = 0;

    if (line == NULL || line_size < 2) {
        return false;
    }

    while (true) {
        int ch = getchar();

        if (ch == EOF) {
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }

        if (ch == '\r') {
            continue;
        }

        if (ch == '\n') {
            if (length == 0) {
                continue;
            }

            line[length] = '\0';
            return true;
        }

        if (length + 1 < line_size) {
            line[length++] = (char) ch;
        }
    }
}

static bool parse_arm_command(const char *line, arm_command_t *command)
{
    unsigned long sample_count = 0;
    unsigned int server_port = 0;
    char sample_id[SAMPLE_ID_SIZE];
    char server_host[HOST_SIZE];

    if (line == NULL || command == NULL) {
        return false;
    }

    if (sscanf(
            line,
            "ARM sample_id=%63s sample_count=%lu server_host=%63s server_port=%u",
            sample_id,
            &sample_count,
            server_host,
            &server_port) != 4) {
        return false;
    }

    if (sample_count == 0 || server_port == 0 || server_port > 65535) {
        return false;
    }

    memset(command, 0, sizeof(*command));
    memcpy(command->sample_id, sample_id, strlen(sample_id) + 1);
    memcpy(command->server_host, server_host, strlen(server_host) + 1);
    command->sample_count = (uint32_t) sample_count;
    command->server_port = (uint16_t) server_port;
    return true;
}

static bool parse_sample_command(
    const char *line,
    const char *command_name,
    char *sample_id,
    size_t sample_id_size)
{
    char format[64];

    if (line == NULL || command_name == NULL || sample_id == NULL || sample_id_size == 0) {
        return false;
    }

    snprintf(format, sizeof(format), "%s sample_id=%%%zus", command_name, sample_id_size - 1);
    if (sscanf(line, format, sample_id) != 1) {
        return false;
    }

    return sample_id[0] != '\0';
}

static bool parse_start_command(
    const char *line,
    char *sample_id,
    size_t sample_id_size,
    uint16_t *delay_ms)
{
    unsigned int parsed_delay_ms = 0;

    if (line == NULL || sample_id == NULL || sample_id_size == 0 || delay_ms == NULL) {
        return false;
    }

    if (sscanf(line, "START sample_id=%63s delay_ms=%u", sample_id, &parsed_delay_ms) == 2) {
        if (parsed_delay_ms > MAX_START_DELAY_MS) {
            return false;
        }
        *delay_ms = (uint16_t) parsed_delay_ms;
        return true;
    }

    if (parse_sample_command(line, "START", sample_id, sample_id_size)) {
        *delay_ms = 0;
        return true;
    }

    return false;
}

static void finalize_success(const char *sample_id, size_t bytes_sent)
{
    xSemaphoreTake(s_session_mutex, portMAX_DELAY);
    reset_session_locked();
    xSemaphoreGive(s_session_mutex);

    printf("REC_UPLOAD_DONE sample_id=%s bytes_sent=%u\n", sample_id, (unsigned) bytes_sent);
    fflush(stdout);
}

static void finalize_abort(const char *sample_id, const char *reason)
{
    xSemaphoreTake(s_session_mutex, portMAX_DELAY);
    reset_session_locked();
    xSemaphoreGive(s_session_mutex);

    print_aborted(sample_id, reason);
}

static void finalize_error(const char *sample_id, const char *reason)
{
    xSemaphoreTake(s_session_mutex, portMAX_DELAY);
    reset_session_locked();
    xSemaphoreGive(s_session_mutex);

    print_error(sample_id, reason);
}

static void capture_task(void *arg)
{
    (void) arg;

    int16_t chunk_buffer[DMA_FRAME_COUNT];
    pcm_clip_header_t header = {
        .magic = {'P', 'C', 'M', '1'},
        .sample_rate = SAMPLE_RATE_HZ,
        .channels = CHANNEL_COUNT,
        .bits_per_sample = BITS_PER_SAMPLE,
    };
    char sample_id[SAMPLE_ID_SIZE];
    uint32_t target_sample_count = 0;
    uint16_t start_delay_ms = 0;
    size_t bytes_sent = 0;
    size_t samples_captured = 0;
    int socket_fd = -1;

    xSemaphoreTake(s_session_mutex, portMAX_DELAY);
    memcpy(sample_id, s_session.sample_id, sizeof(sample_id));
    socket_fd = s_session.socket_fd;
    target_sample_count = s_session.sample_count;
    start_delay_ms = s_session.start_delay_ms;
    xSemaphoreGive(s_session_mutex);

    if (start_delay_ms > 0) {
        vTaskDelay(pdMS_TO_TICKS(start_delay_ms));
    }

    if (s_session.stop_requested) {
        finalize_abort(sample_id, "stop_requested");
        vTaskDelete(NULL);
        return;
    }

    printf("REC_RECORDING sample_id=%s\n", sample_id);
    fflush(stdout);

    header.sample_count = target_sample_count;
    if (!send_all(socket_fd, &header, sizeof(header))) {
        set_led(false);
        finalize_error(sample_id, "header_send_failed");
        vTaskDelete(NULL);
        return;
    }
    bytes_sent += sizeof(header);

    set_led(true);

    while (samples_captured < target_sample_count) {
        size_t samples_read = 0;
        size_t chunk_capacity = target_sample_count - samples_captured;
        esp_err_t result = ESP_OK;

        if (chunk_capacity > DMA_FRAME_COUNT) {
            chunk_capacity = DMA_FRAME_COUNT;
        }

        if (s_session.stop_requested) {
            set_led(false);
            finalize_abort(sample_id, "stop_requested");
            vTaskDelete(NULL);
            return;
        }

        result = audio_capture_read(
            &s_audio_capture,
            chunk_buffer,
            chunk_capacity,
            &samples_read,
            portMAX_DELAY);
        if (result != ESP_OK || samples_read == 0) {
            ESP_LOGE(TAG, "Audio capture failed: %s", esp_err_to_name(result));
            set_led(false);
            finalize_error(sample_id, "capture_read_failed");
            vTaskDelete(NULL);
            return;
        }

        if (!send_all(socket_fd, chunk_buffer, samples_read * sizeof(int16_t))) {
            set_led(false);
            finalize_error(sample_id, "payload_send_failed");
            vTaskDelete(NULL);
            return;
        }

        samples_captured += samples_read;
        bytes_sent += samples_read * sizeof(int16_t);
    }

    set_led(false);
    printf(
        "REC_CAPTURE_DONE sample_id=%s sample_count=%u\n",
        sample_id,
        (unsigned) target_sample_count);
    fflush(stdout);

    shutdown(socket_fd, SHUT_WR);
    finalize_success(sample_id, bytes_sent);
    vTaskDelete(NULL);
}

static void handle_arm_command(const char *line)
{
    arm_command_t command;
    int socket_fd = -1;

    if (!parse_arm_command(line, &command)) {
        print_error("unknown", "invalid_arm_command");
        return;
    }

    xSemaphoreTake(s_session_mutex, portMAX_DELAY);
    if (s_state != REC_STATE_IDLE) {
        xSemaphoreGive(s_session_mutex);
        print_error(command.sample_id, "busy");
        return;
    }
    xSemaphoreGive(s_session_mutex);

    if (!wait_for_wifi_connection(pdMS_TO_TICKS(WIFI_WAIT_TIMEOUT_MS))) {
        print_error(command.sample_id, "wifi_not_connected");
        return;
    }

    socket_fd = connect_to_server(command.server_host, command.server_port);
    if (socket_fd < 0) {
        print_error(command.sample_id, "tcp_connect_failed");
        return;
    }

    xSemaphoreTake(s_session_mutex, portMAX_DELAY);
    memset(&s_session, 0, sizeof(s_session));
    memcpy(s_session.sample_id, command.sample_id, sizeof(s_session.sample_id));
    memcpy(s_session.server_host, command.server_host, sizeof(s_session.server_host));
    s_session.sample_count = command.sample_count;
    s_session.server_port = command.server_port;
    s_session.socket_fd = socket_fd;
    s_session.stop_requested = false;
    s_state = REC_STATE_ARMED;
    xSemaphoreGive(s_session_mutex);

    printf("REC_ARMED sample_id=%s\n", command.sample_id);
    fflush(stdout);
}

static void handle_start_command(const char *line)
{
    char sample_id[SAMPLE_ID_SIZE];
    uint16_t delay_ms = 0;
    BaseType_t task_result = pdFAIL;

    if (!parse_start_command(line, sample_id, sizeof(sample_id), &delay_ms)) {
        print_error("unknown", "invalid_start_command");
        return;
    }

    xSemaphoreTake(s_session_mutex, portMAX_DELAY);
    if (s_state != REC_STATE_ARMED) {
        xSemaphoreGive(s_session_mutex);
        print_error(sample_id, "not_armed");
        return;
    }
    if (strcmp(sample_id, s_session.sample_id) != 0) {
        xSemaphoreGive(s_session_mutex);
        print_error(sample_id, "sample_id_mismatch");
        return;
    }

    s_state = REC_STATE_RECORDING;
    s_session.stop_requested = false;
    s_session.start_delay_ms = delay_ms;
    task_result = xTaskCreate(
        capture_task,
        "dataset_capture",
        CAPTURE_TASK_STACK_SIZE,
        NULL,
        CAPTURE_TASK_PRIORITY,
        &s_capture_task);
    if (task_result != pdPASS) {
        reset_session_locked();
        xSemaphoreGive(s_session_mutex);
        print_error(sample_id, "capture_task_create_failed");
        return;
    }
    xSemaphoreGive(s_session_mutex);

    printf("REC_WAITING sample_id=%s delay_ms=%u\n", sample_id, (unsigned) delay_ms);
    fflush(stdout);
}

static void handle_stop_command(const char *line)
{
    char sample_id[SAMPLE_ID_SIZE];

    if (!parse_sample_command(line, "STOP", sample_id, sizeof(sample_id))) {
        print_error("unknown", "invalid_stop_command");
        return;
    }

    xSemaphoreTake(s_session_mutex, portMAX_DELAY);
    if (s_state == REC_STATE_IDLE) {
        xSemaphoreGive(s_session_mutex);
        return;
    }

    if (strcmp(sample_id, s_session.sample_id) != 0) {
        xSemaphoreGive(s_session_mutex);
        print_error(sample_id, "sample_id_mismatch");
        return;
    }

    if (s_state == REC_STATE_ARMED) {
        reset_session_locked();
        xSemaphoreGive(s_session_mutex);
        print_aborted(sample_id, "stop_before_start");
        return;
    }

    s_session.stop_requested = true;
    xSemaphoreGive(s_session_mutex);
}

static void serial_command_task(void *arg)
{
    char line[LINE_BUFFER_SIZE];

    (void) arg;

    while (true) {
        if (!next_non_empty_line(line, sizeof(line))) {
            continue;
        }

        if (strcmp(line, "PING") == 0) {
            print_kv_line("REC_PONG");
            continue;
        }

        if (strcmp(line, "HELP") == 0) {
            print_kv_line("REC_HELP commands=PING,HELP,ARM sample_id=<id> sample_count=<frames> server_host=<ipv4> server_port=<port>,START sample_id=<id> [delay_ms=<0..5000>],STOP sample_id=<id>");
            continue;
        }

        if (strncmp(line, "ARM ", 4) == 0) {
            handle_arm_command(line);
            continue;
        }

        if (strncmp(line, "START ", 6) == 0) {
            handle_start_command(line);
            continue;
        }

        if (strncmp(line, "STOP ", 5) == 0) {
            handle_stop_command(line);
            continue;
        }

        ESP_LOGW(TAG, "Ignoring unknown command: %s", line);
    }
}

void app_main(void)
{
    audio_capture_config_t capture_config = {
        .sample_rate_hz = SAMPLE_RATE_HZ,
        .dma_frame_count = DMA_FRAME_COUNT,
    };

    setvbuf(stdin, NULL, _IONBF, 0);
    setvbuf(stdout, NULL, _IONBF, 0);

    s_session.socket_fd = -1;
    s_session_mutex = xSemaphoreCreateMutex();
    ESP_ERROR_CHECK(s_session_mutex != NULL ? ESP_OK : ESP_ERR_NO_MEM);

    ESP_ERROR_CHECK(nvs_flash_init());
    init_led();
    init_wifi();
    ESP_ERROR_CHECK(audio_capture_init(&s_audio_capture, &capture_config));

    print_ready_banner();
    ESP_LOGI(TAG, "Starting serial-controlled dataset rerecord prototype");
    ESP_ERROR_CHECK(xTaskCreate(
        serial_command_task,
        "serial_commands",
        4096,
        NULL,
        4,
        NULL) == pdPASS ? ESP_OK : ESP_ERR_NO_MEM);
}
