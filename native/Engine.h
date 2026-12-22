#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
void mel_features(const float *pcm, int n, float *mel, int power_spectrum);
typedef struct {
    int32_t id, frame, duration;
    float confidence;
} Piece;
typedef struct Decoder Decoder;
Decoder *create_decoder(const char *directory);
void release_decoder(Decoder *decoder);
typedef struct LanguageDetector LanguageDetector;
LanguageDetector *open_detector(const char *dir);
void close_detector(LanguageDetector *detector);
const char *identify(LanguageDetector *detector, const char *text, float *confidence);
void decode(Decoder *decoder, int batch, const float *features, const int32_t *frames,
            Piece *output, int32_t *counts);
#ifdef __cplusplus
}
#endif
