#ifndef DENIAL_FSR4_CAP_H
#define DENIAL_FSR4_CAP_H

#include <stdint.h>
#include "fsr4_vk_ctl.h"

#define FSR4_CAP_MAGIC "DFSR4CP1"

/* Self-contained per-frame capture header written by libVkLayer_denial_fsr4
 * when DENIAL_FSR4_DUMP_DIR is set. Followed immediately in the file by:
 *   1) color: rw * rh * 8 bytes (RGBA16F linear HDR)
 *   2) depth: rw * rh * 4 bytes (R32F)
 *   3) mv:    mv_w * mv_h * 4 bytes (RG16F)
 */
struct fsr4_cap_hdr {
	char     magic[8];     /* "DFSR4CP1" */
	uint32_t frame_idx;
	uint32_t out_w;
	uint32_t out_h;
	uint32_t rw;
	uint32_t rh;
	uint32_t mv_w;
	uint32_t mv_h;
	uint32_t static_flags;
	float    game_expo;
	float    expo_curr;
	float    expo_prev;
	uint32_t reserved;
	struct fsr4_vk_dispatch_params params;
};

#endif /* DENIAL_FSR4_CAP_H */
