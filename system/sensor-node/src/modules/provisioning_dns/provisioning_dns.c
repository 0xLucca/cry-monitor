#include "modules/provisioning_dns/provisioning_dns.h"

#include <arpa/inet.h>
#include <errno.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "esp_check.h"
#include "esp_log.h"

static const char *TAG = "provisioning_dns";

#define DNS_SERVER_PORT 53
#define DNS_BUFFER_SIZE 512
#define DNS_RESPONSE_IP "192.168.4.1"

static size_t provisioning_dns_build_response(
    const uint8_t *request,
    size_t request_length,
    uint8_t *response,
    size_t response_capacity)
{
    size_t offset = 12;
    uint16_t query_type = 0;
    uint16_t answer_count = 0;
    size_t response_length = 0;
    in_addr_t answer_ip = inet_addr(DNS_RESPONSE_IP);

    if (request == NULL || response == NULL || request_length < 17 || response_capacity < DNS_BUFFER_SIZE / 4) {
        return 0;
    }

    while (offset < request_length && request[offset] != 0) {
        offset += (size_t) request[offset] + 1U;
    }
    if (offset + 5U > request_length) {
        return 0;
    }

    offset++;
    query_type = (uint16_t) ((request[offset] << 8) | request[offset + 1U]);
    response_length = offset + 4U;

    if (response_capacity < response_length + 16U) {
        return 0;
    }

    memcpy(response, request, response_length);
    response[2] = 0x81;
    response[3] = 0x80;
    response[6] = 0x00;
    response[7] = (query_type == 0x0001 || query_type == 0x00FF) ? 0x01 : 0x00;
    response[8] = 0x00;
    response[9] = 0x00;
    response[10] = 0x00;
    response[11] = 0x00;

    answer_count = (uint16_t) response[7];
    if (answer_count == 0) {
        return response_length;
    }

    response[response_length++] = 0xC0;
    response[response_length++] = 0x0C;
    response[response_length++] = 0x00;
    response[response_length++] = 0x01;
    response[response_length++] = 0x00;
    response[response_length++] = 0x01;
    response[response_length++] = 0x00;
    response[response_length++] = 0x00;
    response[response_length++] = 0x00;
    response[response_length++] = 0x3C;
    response[response_length++] = 0x00;
    response[response_length++] = 0x04;
    memcpy(response + response_length, &answer_ip, sizeof(answer_ip));
    response_length += sizeof(answer_ip);

    return response_length;
}

static void provisioning_dns_task(void *arg)
{
    provisioning_dns_server_t *server = (provisioning_dns_server_t *) arg;
    struct sockaddr_in bind_address = {0};
    uint8_t request_buffer[DNS_BUFFER_SIZE];
    uint8_t response_buffer[DNS_BUFFER_SIZE];

    bind_address.sin_family = AF_INET;
    bind_address.sin_port = htons(DNS_SERVER_PORT);
    bind_address.sin_addr.s_addr = htonl(INADDR_ANY);

    server->socket_fd = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    if (server->socket_fd < 0) {
        ESP_LOGE(TAG, "Failed to create DNS socket: errno=%d", errno);
        server->running = false;
        server->task_handle = NULL;
        vTaskDelete(NULL);
        return;
    }

    if (bind(server->socket_fd, (struct sockaddr *) &bind_address, sizeof(bind_address)) != 0) {
        ESP_LOGE(TAG, "Failed to bind DNS socket: errno=%d", errno);
        close(server->socket_fd);
        server->socket_fd = -1;
        server->running = false;
        server->task_handle = NULL;
        vTaskDelete(NULL);
        return;
    }

    ESP_LOGI(TAG, "DNS catch-all server listening on %s:%d", DNS_RESPONSE_IP, DNS_SERVER_PORT);

    while (server->running) {
        struct sockaddr_in client_address = {0};
        socklen_t client_length = sizeof(client_address);
        ssize_t received = recvfrom(
            server->socket_fd,
            request_buffer,
            sizeof(request_buffer),
            0,
            (struct sockaddr *) &client_address,
            &client_length);

        if (received < 0) {
            if (errno == EINTR) {
                continue;
            }
            ESP_LOGW(TAG, "DNS recvfrom failed: errno=%d", errno);
            continue;
        }

        size_t response_length = provisioning_dns_build_response(
            request_buffer,
            (size_t) received,
            response_buffer,
            sizeof(response_buffer));
        if (response_length == 0) {
            continue;
        }

        sendto(
            server->socket_fd,
            response_buffer,
            response_length,
            0,
            (struct sockaddr *) &client_address,
            client_length);
    }

    if (server->socket_fd >= 0) {
        close(server->socket_fd);
    }

    server->socket_fd = -1;
    server->task_handle = NULL;
    vTaskDelete(NULL);
}

esp_err_t provisioning_dns_start(provisioning_dns_server_t *server)
{
    if (server == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    if (server->running) {
        return ESP_OK;
    }

    memset(server, 0, sizeof(*server));
    server->socket_fd = -1;
    server->running = true;
    if (xTaskCreate(provisioning_dns_task, "prov_dns", 4096, server, 4, &server->task_handle) != pdPASS) {
        server->running = false;
        return ESP_ERR_NO_MEM;
    }

    return ESP_OK;
}

void provisioning_dns_stop(provisioning_dns_server_t *server)
{
    if (server == NULL || !server->running) {
        return;
    }

    server->running = false;
    if (server->socket_fd >= 0) {
        close(server->socket_fd);
    }
}
