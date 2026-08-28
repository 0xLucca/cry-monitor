#include "modules/provisioning_http/provisioning_http.h"

#include <ctype.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_check.h"
#include "esp_log.h"

#include "modules/wifi_provisioning/wifi_provisioning.h"

static const char *TAG = "provisioning_http";

static const char *PROVISIONING_PAGE_HTML =
    "<!doctype html><html><head><meta charset='utf-8'>"
    "<meta name='viewport' content='width=device-width,initial-scale=1'>"
    "<title>Cry Monitor Setup</title>"
    "<style>"
    "body{font-family:Arial,sans-serif;background:#f5f3ee;color:#1f1b16;margin:0;padding:24px;}"
    "main{max-width:540px;margin:0 auto;background:#fffdf8;border-radius:16px;padding:24px;"
    "box-shadow:0 10px 30px rgba(0,0,0,.08);}h1{margin-top:0;font-size:1.8rem;}"
    "label{display:block;margin:14px 0 6px;font-weight:600;}select,input,button{width:100%;"
    "padding:12px;border-radius:10px;border:1px solid #c9c0b4;font-size:1rem;box-sizing:border-box;}"
    "button{background:#166534;color:#fff;border:none;font-weight:700;cursor:pointer;margin-top:16px;}"
    "button.secondary{background:#9a3412;}button.danger{background:#b91c1c;}small{display:block;margin-top:6px;color:#5b5247;}"
    "#status,#result{margin-top:16px;padding:12px;border-radius:10px;background:#efe7da;}"
    "</style></head><body><main><h1>Cry Monitor Sensor Setup</h1>"
    "<p>Connect the sensor to Wi-Fi and pair it with the receiver. This fixed-password setup network is for laboratory use only.</p>"
    "<div id='status'>Loading status...</div>"
    "<label for='networks'>Nearby networks</label><select id='networks'><option value=''>Manual entry</option></select>"
    "<small>The list refreshes from the ESP32 scan cache.</small>"
    "<form id='setup-form'>"
    "<label for='ssid'>SSID</label><input id='ssid' name='ssid' maxlength='32' autocomplete='off' required>"
    "<label for='password'>Password</label><input id='password' name='password' type='password' maxlength='63' autocomplete='current-password'>"
    "<label for='pairing'>Receiver pairing code</label><input id='pairing' name='pairing' maxlength='45' autocomplete='off' autocapitalize='characters' spellcheck='false'>"
    "<small id='pairing-help'>Required on first setup. Hyphens and spaces are optional.</small>"
    "<button type='submit'>Validate and connect</button></form>"
    "<button id='wifi-reset' class='secondary' type='button'>Reset Wi-Fi only</button>"
    "<button id='factory-reset' class='danger' type='button'>Reset Wi-Fi and receiver pairing</button>"
    "<div id='result'>Waiting for input.</div>"
    "<script>"
    "const statusEl=document.getElementById('status');"
    "const resultEl=document.getElementById('result');"
    "const ssidInput=document.getElementById('ssid');"
    "const networksSelect=document.getElementById('networks');const pairingInput=document.getElementById('pairing');"
    "async function refreshStatus(){const res=await fetch('/status',{cache:'no-store'});"
    "const data=await res.json();statusEl.textContent=`Mode: ${data.mode} | Station: ${data.station_state} | Pairing: ${data.paired?'paired':'unpaired'}`+(data.receiver_id?` | Receiver: ${data.receiver_id}`:'')+(data.receiver_validation_active?' | Validating receiver...':'')+(data.last_error?` | Last error: ${data.last_error}`:'');pairingInput.required=!data.paired;document.getElementById('pairing-help').textContent=data.paired?'Leave blank to preserve the existing receiver pairing. Enter a new code to replace it.':'Required on first setup. Hyphens and spaces are optional.';}"
    "async function refreshNetworks(){const res=await fetch('/networks',{cache:'no-store'});"
    "const networks=await res.json();networksSelect.innerHTML=\"<option value=''>Manual entry</option>\";"
    "for(const network of networks){const option=document.createElement('option');option.value=network.ssid;"
    "option.textContent=`${network.ssid} (${network.rssi} dBm, ch ${network.channel})`;networksSelect.appendChild(option);}}"
    "networksSelect.addEventListener('change',()=>{if(networksSelect.value){ssidInput.value=networksSelect.value;}});"
    "document.getElementById('setup-form').addEventListener('submit',async(event)=>{event.preventDefault();"
    "resultEl.textContent='Testing Wi-Fi and receiver pairing...';const normalized=pairingInput.value.toUpperCase().replace(/[-\\s]/g,'');pairingInput.value=normalized.replace(/(.{4})/g,'$1-').replace(/-$/,'');const body=new URLSearchParams({ssid:ssidInput.value,password:document.getElementById('password').value,pairing_code:normalized});"
    "const res=await fetch('/configure',{method:'POST',headers:{'Content-Type':'application/x-www-form-urlencoded'},body});"
    "const data=await res.json();resultEl.textContent=data.message||data.error||'Request finished.';await refreshStatus();});"
    "document.getElementById('wifi-reset').addEventListener('click',async()=>{resultEl.textContent='Clearing Wi-Fi while preserving pairing...';const res=await fetch('/reset/wifi',{method:'POST'});const data=await res.json();resultEl.textContent=data.message||data.error||'Reset requested.';});"
    "document.getElementById('factory-reset').addEventListener('click',async()=>{if(!confirm('Clear Wi-Fi and receiver pairing?'))return;resultEl.textContent='Clearing all provisioning state...';const res=await fetch('/reset/factory',{method:'POST'});const data=await res.json();resultEl.textContent=data.message||data.error||'Reset requested.';});"
    "refreshStatus();refreshNetworks();setInterval(refreshStatus,4000);setInterval(refreshNetworks,15000);"
    "</script></main></body></html>";

static const char *CAPTIVE_PORTAL_URIS[] = {
    "/generate_204",
    "/gen_204",
    "/hotspot-detect.html",
    "/canonical.html",
    "/success.txt",
    "/ncsi.txt",
    "/connecttest.txt",
    "/fwlink",
};

static bool provisioning_http_append_format(char **cursor, size_t *remaining, const char *format, ...)
{
    va_list args;
    int written = 0;

    if (cursor == NULL || *cursor == NULL || remaining == NULL || *remaining == 0 || format == NULL) {
        return false;
    }

    va_start(args, format);
    written = vsnprintf(*cursor, *remaining, format, args);
    va_end(args);
    if (written < 0 || (size_t) written >= *remaining) {
        return false;
    }

    *cursor += written;
    *remaining -= (size_t) written;
    return true;
}

static bool provisioning_http_append_json_string(char **cursor, size_t *remaining, const char *value)
{
    if (!provisioning_http_append_format(cursor, remaining, "\"")) {
        return false;
    }

    if (value != NULL) {
        for (const unsigned char *current = (const unsigned char *) value; *current != '\0'; ++current) {
            switch (*current) {
            case '"':
            case '\\':
                if (!provisioning_http_append_format(cursor, remaining, "\\%c", *current)) {
                    return false;
                }
                break;
            case '\b':
                if (!provisioning_http_append_format(cursor, remaining, "\\b")) {
                    return false;
                }
                break;
            case '\f':
                if (!provisioning_http_append_format(cursor, remaining, "\\f")) {
                    return false;
                }
                break;
            case '\n':
                if (!provisioning_http_append_format(cursor, remaining, "\\n")) {
                    return false;
                }
                break;
            case '\r':
                if (!provisioning_http_append_format(cursor, remaining, "\\r")) {
                    return false;
                }
                break;
            case '\t':
                if (!provisioning_http_append_format(cursor, remaining, "\\t")) {
                    return false;
                }
                break;
            default:
                if (iscntrl(*current)) {
                    if (!provisioning_http_append_format(cursor, remaining, "\\u%04x", *current)) {
                        return false;
                    }
                } else if (!provisioning_http_append_format(cursor, remaining, "%c", *current)) {
                    return false;
                }
                break;
            }
        }
    }

    return provisioning_http_append_format(cursor, remaining, "\"");
}

static esp_err_t provisioning_http_send_redirect(httpd_req_t *request, const char *location)
{
    httpd_resp_set_status(request, "302 Found");
    httpd_resp_set_hdr(request, "Location", location);
    httpd_resp_set_type(request, "text/plain");
    return httpd_resp_send(request, "Redirecting", HTTPD_RESP_USE_STRLEN);
}

static esp_err_t provisioning_http_send_json(httpd_req_t *request, int status_code, const char *body)
{
    httpd_resp_set_type(request, "application/json");
    httpd_resp_set_hdr(request, "Cache-Control", "no-store");
    if (status_code >= 400) {
        httpd_resp_set_status(request, "400 Bad Request");
    }
    return httpd_resp_send(request, body, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t provisioning_http_read_body(httpd_req_t *request, char *buffer, size_t buffer_size)
{
    int remaining = request->content_len;
    int offset = 0;

    if (buffer == NULL || buffer_size == 0) {
        return ESP_ERR_INVALID_ARG;
    }

    if (request->content_len <= 0 || (size_t) request->content_len >= buffer_size) {
        return ESP_ERR_INVALID_SIZE;
    }

    while (remaining > 0) {
        int received = httpd_req_recv(request, buffer + offset, remaining);
        if (received <= 0) {
            return ESP_FAIL;
        }

        offset += received;
        remaining -= received;
    }

    buffer[offset] = '\0';
    return ESP_OK;
}

static void provisioning_http_url_decode(char *value)
{
    char *source = value;
    char *destination = value;

    while (source != NULL && *source != '\0') {
        if (*source == '+' ) {
            *destination++ = ' ';
            source++;
            continue;
        }

        if (*source == '%' && isxdigit((unsigned char) source[1]) && isxdigit((unsigned char) source[2])) {
            char hex[3] = {source[1], source[2], '\0'};

            *destination++ = (char) strtol(hex, NULL, 16);
            source += 3;
            continue;
        }

        *destination++ = *source++;
    }

    *destination = '\0';
}

static bool provisioning_http_extract_form_field(
    const char *body,
    const char *field_name,
    char *output,
    size_t output_size)
{
    const char *cursor = body;
    size_t field_name_length = strlen(field_name);

    while (cursor != NULL && *cursor != '\0') {
        const char *next = strchr(cursor, '&');
        size_t field_length = next == NULL ? strlen(cursor) : (size_t) (next - cursor);

        if (field_length > field_name_length &&
            strncmp(cursor, field_name, field_name_length) == 0 &&
            cursor[field_name_length] == '=') {
            snprintf(
                output,
                output_size,
                "%.*s",
                (int) (field_length - field_name_length - 1U),
                cursor + field_name_length + 1U);
            provisioning_http_url_decode(output);
            return true;
        }

        cursor = next == NULL ? NULL : next + 1;
    }

    return false;
}

static bool provisioning_http_extract_json_field(
    const char *body,
    const char *field_name,
    char *output,
    size_t output_size)
{
    char pattern[32];
    const char *field = NULL;
    const char *value_start = NULL;
    const char *value_end = NULL;

    snprintf(pattern, sizeof(pattern), "\"%s\"", field_name);
    field = strstr(body, pattern);
    if (field == NULL) {
        return false;
    }

    value_start = strchr(field + strlen(pattern), ':');
    if (value_start == NULL) {
        return false;
    }

    value_start++;
    while (*value_start != '\0' && isspace((unsigned char) *value_start)) {
        value_start++;
    }

    if (*value_start != '"') {
        return false;
    }

    value_start++;
    value_end = strchr(value_start, '"');
    if (value_end == NULL) {
        return false;
    }

    snprintf(output, output_size, "%.*s", (int) (value_end - value_start), value_start);
    return true;
}

static esp_err_t provisioning_http_root_handler(httpd_req_t *request)
{
    httpd_resp_set_type(request, "text/html");
    httpd_resp_set_hdr(request, "Cache-Control", "no-store");
    return httpd_resp_send(request, PROVISIONING_PAGE_HTML, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t provisioning_http_status_handler(httpd_req_t *request)
{
    wifi_provisioning_t *owner = (wifi_provisioning_t *) request->user_ctx;
    wifi_provisioning_status_t status = {0};
    char body[512];
    char *cursor = body;
    size_t remaining = sizeof(body);

    ESP_RETURN_ON_ERROR(wifi_provisioning_get_status(owner, &status), TAG, "Failed to get provisioning status");
    if (!provisioning_http_append_format(&cursor, &remaining, "{")) {
        return ESP_ERR_NO_MEM;
    }
    if (!provisioning_http_append_format(&cursor, &remaining, "\"mode\":")) {
        return ESP_ERR_NO_MEM;
    }
    if (!provisioning_http_append_json_string(
            &cursor,
            &remaining,
            status.provisioning_active ? "provisioning" : "station")) {
        return ESP_ERR_NO_MEM;
    }
    if (!provisioning_http_append_format(&cursor, &remaining, ",\"station_state\":")) {
        return ESP_ERR_NO_MEM;
    }
    if (!provisioning_http_append_json_string(
            &cursor,
            &remaining,
            wifi_station_state_to_string(status.station_status.state))) {
        return ESP_ERR_NO_MEM;
    }
    if (!provisioning_http_append_format(&cursor, &remaining, ",\"ap_ssid\":")) {
        return ESP_ERR_NO_MEM;
    }
    if (!provisioning_http_append_json_string(&cursor, &remaining, status.ap_ssid)) {
        return ESP_ERR_NO_MEM;
    }
    if (!provisioning_http_append_format(&cursor, &remaining, ",\"last_error\":")) {
        return ESP_ERR_NO_MEM;
    }
    if (!provisioning_http_append_json_string(&cursor, &remaining, status.last_error)) {
        return ESP_ERR_NO_MEM;
    }
    if (!provisioning_http_append_format(
            &cursor,
            &remaining,
            ",\"paired\":%s,\"receiver_validation_active\":%s,\"receiver_id\":",
            status.paired ? "true" : "false",
            status.receiver_validation_active ? "true" : "false")) {
        return ESP_ERR_NO_MEM;
    }
    if (!provisioning_http_append_json_string(&cursor, &remaining, status.receiver_id)) {
        return ESP_ERR_NO_MEM;
    }
    if (!provisioning_http_append_format(
            &cursor, &remaining, ",\"reboot_scheduled\":%s}", status.reboot_scheduled ? "true" : "false")) {
        return ESP_ERR_NO_MEM;
    }

    return provisioning_http_send_json(request, 200, body);
}

static esp_err_t provisioning_http_networks_handler(httpd_req_t *request)
{
    wifi_provisioning_t *owner = (wifi_provisioning_t *) request->user_ctx;
    wifi_station_network_t networks[WIFI_PROVISIONING_MAX_NETWORKS];
    size_t network_count = 0;
    size_t body_size = 128 + (WIFI_PROVISIONING_MAX_NETWORKS * 160);
    char *body = NULL;
    char *cursor = NULL;
    size_t remaining = 0;
    esp_err_t result = ESP_OK;

    result = wifi_provisioning_get_networks(owner, networks, WIFI_PROVISIONING_MAX_NETWORKS, &network_count);
    if (result != ESP_OK) {
        return provisioning_http_send_json(request, 400, "{\"error\":\"Failed to scan networks\"}");
    }

    body = calloc(1, body_size);
    ESP_RETURN_ON_FALSE(body != NULL, ESP_ERR_NO_MEM, TAG, "Failed to allocate networks JSON");
    cursor = body;
    remaining = body_size;

    if (!provisioning_http_append_format(&cursor, &remaining, "[")) {
        free(body);
        return ESP_ERR_NO_MEM;
    }

    for (size_t index = 0; index < network_count; ++index) {
        if (index > 0 && !provisioning_http_append_format(&cursor, &remaining, ",")) {
            free(body);
            return ESP_ERR_NO_MEM;
        }
        if (!provisioning_http_append_format(&cursor, &remaining, "{\"ssid\":")) {
            free(body);
            return ESP_ERR_NO_MEM;
        }
        if (!provisioning_http_append_json_string(&cursor, &remaining, networks[index].ssid)) {
            free(body);
            return ESP_ERR_NO_MEM;
        }
        if (!provisioning_http_append_format(
                &cursor,
                &remaining,
                ",\"rssi\":%d,\"authmode\":%d,\"channel\":%u}",
                networks[index].rssi,
                (int) networks[index].authmode,
                networks[index].channel)) {
            free(body);
            return ESP_ERR_NO_MEM;
        }
    }

    if (!provisioning_http_append_format(&cursor, &remaining, "]")) {
        free(body);
        return ESP_ERR_NO_MEM;
    }

    result = provisioning_http_send_json(request, 200, body);
    free(body);
    return result;
}

static esp_err_t provisioning_http_configure_handler(httpd_req_t *request)
{
    wifi_provisioning_t *owner = (wifi_provisioning_t *) request->user_ctx;
    wifi_provisioning_status_t status = {0};
    char body[384];
    char ssid[WIFI_CREDENTIALS_MAX_SSID_LEN + 1] = {0};
    char password[WIFI_CREDENTIALS_MAX_PASSWORD_LEN + 1] = {0};
    char pairing_code[64] = {0};
    char response[256];
    const char *content_type = NULL;
    esp_err_t result = ESP_OK;

    result = provisioning_http_read_body(request, body, sizeof(body));
    if (result != ESP_OK) {
        return provisioning_http_send_json(request, 400, "{\"error\":\"Invalid request body\"}");
    }

    content_type = httpd_req_get_hdr_value_len(request, "Content-Type") > 0 ? "set" : NULL;
    if (content_type != NULL) {
        char header_value[64];

        if (httpd_req_get_hdr_value_str(request, "Content-Type", header_value, sizeof(header_value)) == ESP_OK &&
            strstr(header_value, "application/json") != NULL) {
            provisioning_http_extract_json_field(body, "ssid", ssid, sizeof(ssid));
            provisioning_http_extract_json_field(body, "password", password, sizeof(password));
            provisioning_http_extract_json_field(body, "pairing_code", pairing_code, sizeof(pairing_code));
        } else {
            provisioning_http_extract_form_field(body, "ssid", ssid, sizeof(ssid));
            provisioning_http_extract_form_field(body, "password", password, sizeof(password));
            provisioning_http_extract_form_field(body, "pairing_code", pairing_code, sizeof(pairing_code));
        }
    } else {
        provisioning_http_extract_form_field(body, "ssid", ssid, sizeof(ssid));
        provisioning_http_extract_form_field(body, "password", password, sizeof(password));
        provisioning_http_extract_form_field(body, "pairing_code", pairing_code, sizeof(pairing_code));
    }

    if (ssid[0] == '\0') {
        return provisioning_http_send_json(request, 400, "{\"error\":\"SSID is required\"}");
    }

    result = wifi_provisioning_submit_credentials(owner, ssid, password, pairing_code);
    if (result == ESP_OK) {
        snprintf(
            response,
            sizeof(response),
            "{\"ok\":true,\"message\":\"Testing Wi-Fi and TLS receiver pairing. The setup network may disconnect temporarily.\"}");
        return provisioning_http_send_json(request, 200, response);
    }

    wifi_provisioning_get_status(owner, &status);
    snprintf(
        response,
        sizeof(response),
        "{\"ok\":false,\"error\":\"%s\"}",
        status.last_error[0] == '\0' ? "Wi-Fi provisioning failed" : status.last_error);
    return provisioning_http_send_json(request, 400, response);
}

static esp_err_t provisioning_http_wifi_reset_handler(httpd_req_t *request)
{
    wifi_provisioning_t *owner = (wifi_provisioning_t *) request->user_ctx;
    esp_err_t result = wifi_provisioning_request_wifi_reset(owner);

    if (result != ESP_OK) {
        return provisioning_http_send_json(request, 400, "{\"error\":\"Failed to reset Wi-Fi credentials\"}");
    }

    return provisioning_http_send_json(request, 200, "{\"ok\":true,\"message\":\"Wi-Fi credentials cleared; receiver pairing preserved. Rebooting.\"}");
}

static esp_err_t provisioning_http_factory_reset_handler(httpd_req_t *request)
{
    wifi_provisioning_t *owner = (wifi_provisioning_t *) request->user_ctx;
    esp_err_t result = wifi_provisioning_request_factory_reset(owner);
    if (result != ESP_OK) {
        return provisioning_http_send_json(request, 400, "{\"error\":\"Failed to reset provisioning state\"}");
    }
    return provisioning_http_send_json(request, 200, "{\"ok\":true,\"message\":\"Wi-Fi and receiver pairing cleared. Rebooting.\"}");
}

static esp_err_t provisioning_http_redirect_handler(httpd_req_t *request)
{
    return provisioning_http_send_redirect(request, "/");
}

static esp_err_t provisioning_http_not_found_handler(httpd_req_t *request, httpd_err_code_t error)
{
    (void) error;
    return provisioning_http_send_redirect(request, "/");
}

esp_err_t provisioning_http_start(provisioning_http_server_t *server, struct wifi_provisioning *owner)
{
    httpd_config_t config = HTTPD_DEFAULT_CONFIG();
    httpd_uri_t root_uri = {
        .uri = "/",
        .method = HTTP_GET,
        .handler = provisioning_http_root_handler,
        .user_ctx = owner,
    };
    httpd_uri_t networks_uri = {
        .uri = "/networks",
        .method = HTTP_GET,
        .handler = provisioning_http_networks_handler,
        .user_ctx = owner,
    };
    httpd_uri_t status_uri = {
        .uri = "/status",
        .method = HTTP_GET,
        .handler = provisioning_http_status_handler,
        .user_ctx = owner,
    };
    httpd_uri_t configure_uri = {
        .uri = "/configure",
        .method = HTTP_POST,
        .handler = provisioning_http_configure_handler,
        .user_ctx = owner,
    };
    httpd_uri_t wifi_reset_uri = {
        .uri = "/reset/wifi",
        .method = HTTP_POST,
        .handler = provisioning_http_wifi_reset_handler,
        .user_ctx = owner,
    };
    httpd_uri_t factory_reset_uri = {
        .uri = "/reset/factory",
        .method = HTTP_POST,
        .handler = provisioning_http_factory_reset_handler,
        .user_ctx = owner,
    };

    if (server == NULL || owner == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    if (server->handle != NULL) {
        return ESP_OK;
    }

    memset(server, 0, sizeof(*server));
    server->owner = owner;
    config.max_uri_handlers = 16;
    config.lru_purge_enable = true;

    ESP_RETURN_ON_ERROR(httpd_start(&server->handle, &config), TAG, "Failed to start HTTP server");
    ESP_RETURN_ON_ERROR(httpd_register_uri_handler(server->handle, &root_uri), TAG, "Failed to register root route");
    ESP_RETURN_ON_ERROR(httpd_register_uri_handler(server->handle, &networks_uri), TAG, "Failed to register /networks");
    ESP_RETURN_ON_ERROR(httpd_register_uri_handler(server->handle, &status_uri), TAG, "Failed to register /status");
    ESP_RETURN_ON_ERROR(httpd_register_uri_handler(server->handle, &configure_uri), TAG, "Failed to register /configure");
    ESP_RETURN_ON_ERROR(httpd_register_uri_handler(server->handle, &wifi_reset_uri), TAG, "Failed to register Wi-Fi reset");
    ESP_RETURN_ON_ERROR(httpd_register_uri_handler(server->handle, &factory_reset_uri), TAG, "Failed to register factory reset");

    for (size_t index = 0; index < sizeof(CAPTIVE_PORTAL_URIS) / sizeof(CAPTIVE_PORTAL_URIS[0]); ++index) {
        httpd_uri_t redirect_uri = {
            .uri = CAPTIVE_PORTAL_URIS[index],
            .method = HTTP_GET,
            .handler = provisioning_http_redirect_handler,
            .user_ctx = owner,
        };

        ESP_RETURN_ON_ERROR(httpd_register_uri_handler(server->handle, &redirect_uri), TAG, "Failed to register captive portal route");
    }

    ESP_RETURN_ON_ERROR(
        httpd_register_err_handler(server->handle, HTTPD_404_NOT_FOUND, provisioning_http_not_found_handler),
        TAG,
        "Failed to register 404 redirect handler");
    ESP_LOGI(TAG, "Provisioning HTTP server listening on http://192.168.4.1/");
    return ESP_OK;
}

void provisioning_http_stop(provisioning_http_server_t *server)
{
    if (server == NULL || server->handle == NULL) {
        return;
    }

    httpd_stop(server->handle);
    server->handle = NULL;
}
