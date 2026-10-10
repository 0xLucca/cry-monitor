#ifndef SENSOR_NODE_RECEIVER_CONNECTION_H
#define SENSOR_NODE_RECEIVER_CONNECTION_H

#include <stddef.h>
#include <stdint.h>

#include "esp_err.h"

#include "modules/receiver_credentials/receiver_credentials.h"

// One authenticated connection, owned by one task, for one clip. Opening it
// does not transmit audio; the caller may finish recording before sending.
typedef struct receiver_upload_session receiver_upload_session_t;

esp_err_t receiver_connection_open_upload(
    receiver_credentials_t *credentials,
    receiver_upload_session_t **session,
    char *error,
    size_t error_size);
void receiver_connection_close_upload(receiver_upload_session_t **session);
// Begin/write/finish emit the same PCM2 frame as the buffered API. A failed
// write consumes the session; retry the whole clip on a fresh connection.
esp_err_t receiver_connection_begin_pcm2(
    receiver_upload_session_t *session,
    uint32_t sample_rate, uint16_t channels, uint16_t bits_per_sample,
    size_t sample_count, uint32_t pre_trigger_samples,
    float trigger_score, float trigger_threshold,
    uint32_t inference_duration_us, uint32_t sequence,
    char *error, size_t error_size);
esp_err_t receiver_connection_write_pcm2(
    receiver_upload_session_t *session, const int16_t *samples, size_t sample_count,
    char *error, size_t error_size);
esp_err_t receiver_connection_finish_pcm2(
    receiver_upload_session_t *session, char *error, size_t error_size);
esp_err_t receiver_connection_send_pcm2_prepared(
    receiver_upload_session_t *session,
    uint32_t sample_rate,
    uint16_t channels,
    uint16_t bits_per_sample,
    const int16_t *samples,
    size_t sample_count,
    uint32_t pre_trigger_samples,
    float trigger_score,
    float trigger_threshold,
    uint32_t inference_duration_us,
    uint32_t sequence,
    char *error,
    size_t error_size);

esp_err_t receiver_connection_validate(
    receiver_credentials_t *credentials,
    char *error,
    size_t error_size);
esp_err_t receiver_connection_ping(
    receiver_credentials_t *credentials,
    char *error,
    size_t error_size);
esp_err_t receiver_connection_send_pcm1(
    receiver_credentials_t *credentials,
    uint32_t sample_rate,
    uint16_t channels,
    uint16_t bits_per_sample,
    const int16_t *first_segment,
    size_t first_segment_samples,
    const int16_t *second_segment,
    size_t second_segment_samples,
    char *error,
    size_t error_size);
esp_err_t receiver_connection_send_pcm2(
    receiver_credentials_t *credentials,
    uint32_t sample_rate,
    uint16_t channels,
    uint16_t bits_per_sample,
    const int16_t *samples,
    size_t sample_count,
    uint32_t pre_trigger_samples,
    float trigger_score,
    float trigger_threshold,
    uint32_t inference_duration_us,
    uint32_t sequence,
    char *error,
    size_t error_size);

#endif  /* SENSOR_NODE_RECEIVER_CONNECTION_H */
