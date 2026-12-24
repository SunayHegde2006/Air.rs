#include "air.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    AirEngineHandle* h = air_engine_init("tests/fixtures/bert", "{\"max_tokens\":4,\"temperature\":0.0}");
    if (!h) {
        fprintf(stderr, "air_engine_init failed\n");
        return 1;
    }

    uint32_t tokens[4] = {1, 2, 3, 4};
    float emb[256];
    int32_t dim = air_engine_embed(h, tokens, 4, 0, 1, emb, 256);
    if (dim <= 0) {
        fprintf(stderr, "air_engine_embed failed: %d\n", dim);
        air_engine_free(h);
        return 2;
    }

    double sq = 0.0;
    for (int32_t i = 0; i < dim; ++i) {
        sq += (double)emb[i] * (double)emb[i];
    }
    double norm = sqrt(sq);
    if (fabs(norm - 1.0) > 1e-3) {
        fprintf(stderr, "embedding norm check failed: %f\n", norm);
        air_engine_free(h);
        return 3;
    }

    char out[512];
    int32_t rc = air_engine_generate(h, "hello air", out, sizeof(out));
    if (rc != 0 || strlen(out) == 0) {
        fprintf(stderr, "air_engine_generate failed: %d\n", rc);
        air_engine_free(h);
        return 4;
    }

    air_engine_free(h);
    printf("ABI_SMOKE_OK dim=%d norm=%.6f\n", dim, norm);
    return 0;
}

