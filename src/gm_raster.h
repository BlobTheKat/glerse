/*
 * gm_raster.h: tile rasteriser front end for Gamma's software (WASM) backend.
 *
 * A worker calls gm_raster_tile() for each tile it owns. For each draw, the
 * wrapper transforms every sprite's geometry, clips it, rasterises it into a
 * coverage mask for the tile, sets up interpolation planes, then calls the
 * draw's JIT-compiled pipeline once for each mask (once per triangle, or once
 * per sprite when the geometry allows merging). The pipeline has blend,
 * depth, stencil and target formats built in.
 *
 * Supported drawables (all four of Gamma's matrix layouts):
 *     mat_floats  drawable              vertex   output
 *      6          Drw2D                 x y      X Y      (affine)
 *      8          Drw3t2D (sub3d)       x y z    X Y      (orthographic)
 *      9          Drw2t3D (subPersp)    x y      X Y W    (perspective)
 *     12          Drw3D   (sub3dPersp)  x y z    X Y W    (perspective)
 *   The matrix is row-major, one row per output, each row [const, x, y, (z)],
 *   in surface units ((0,0)-(1,1) = the viewport), as Gamma packs it.
 *   Like Gamma's vertex shader (gl_Position.z = 1e-19), the only depth clip
 *   is w >= 1e-19.
 *
 * Primitives (Gamma has no point size or line width, so both are 1 px):
 *   - Triangles (list, strip, fan), with CW_ONLY / CCW_ONLY culling.
 *   - Lines (list, strip, loop): GL's diamond-exit rule, exactly. A pixel is
 *     drawn iff the segment crosses its diamond |x - cx| + |y - cy| < 1/2 and
 *     its end point isn't inside, so a strip draws shared vertices once.
 *     Attributes use GL's t = (p - a).(b - a) / |b - a|^2, perspective-correct.
 *   - Points: the pixel containing the point. Attributes are not interpolated.
 *   One pipeline call per triangle, line segment or point (per tile), except
 *   merged sprites (see GM_GEO_DISJOINT).
 *
 * Conventions
 *   - Pixel (x, y) uses GL window coordinates: y = 0 is the bottom row, and
 *     the sample point is the pixel centre (x + .5, y + .5).
 *   - All texture and target memory uses sawtooth order:
 *       offset(x, y) = (y & ~1) * S + (x << 1 | (y & 1))      (in pixels)
 *     where S = GM_STRIDE(width) is the width rounded up to even. So an
 *     aligned 2x2 quad is 4 consecutive pixels, with lane
 *     L = (x & 1) << 1 | (y & 1) inside it. Both sizes must be padded to even:
 *     a level takes GM_LEVEL_PIXELS(width, height) pixels per layer. Pipelines
 *     load and store whole quads, so without the padding, quads on the right
 *     edge would overlap pixels that another thread's tile owns.
 *   - A tile is 32x32 pixels = 16x16 quads = 4x4 coarse blocks of 8x8 pixels.
 *
 * No globals: all scratch lives on the stack, so this can run on many
 * threads that share one wasm memory.
 */
#ifndef GM_RASTER_H
#define GM_RASTER_H

#include <stdint.h>

#define GM_TILE        32u   /* tile edge, pixels */
#define GM_TILE_QUADS  16u   /* tile edge, 2x2 quads */
#define GM_BLOCK        8u   /* coarse block edge, pixels (4x4 quads) */
#define GM_MAX_TARGETS  8u
#define GM_MAX_ATTRS   64u   /* 32-bit vertex attribute components, not counting pos */
#define GM_MAX_MIPS    16u

#define GM_STRIDE(w)          (((uint32_t)(w) + 1u) & ~1u)
#define GM_LEVEL_PIXELS(w, h) (GM_STRIDE(w) * GM_STRIDE(h))

/* Primitive types and flags, same values as Gamma's */
enum {
	GM_POINTS = 0, GM_LINES = 1, GM_LINE_LOOP = 2, GM_LINE_STRIP = 3,
	GM_TRIANGLES = 4, GM_TRIANGLE_STRIP = 5, GM_TRIANGLE_FAN = 6,
	GM_PRIM_MASK = 15, GM_CW_ONLY = 16, GM_CCW_ONLY = 32,
};

/* Geometry flags */
enum {
	/* The geometry's triangles never overlap (e.g. Geometry2D.SQUARE). When
	 * the geometry is also 2D with no extra attributes, all of a sprite's
	 * triangles go into one mask and one pipeline call. */
	GM_GEO_DISJOINT = 1,
};

/*
 * Coverage of one primitive (or one merged sprite) in one tile.
 *
 * fine[qy] covers quad row qy (pixel rows 2qy and 2qy+1). Nibble qx (bits
 * 4qx..4qx+3) covers quad qx, and bit L of the nibble is sawtooth lane L.
 * So the nibble maps straight onto the 4 i32 lanes of a v128 holding that
 * quad. Equivalently, pixel (x, y) is bit 2x + (y & 1) of fine[y >> 1].
 *
 * coarse: bit (by*4 + bx) set if 8x8 block (bx, by) has any coverage.
 * full:   bit set if that block is fully covered (all 16 nibbles are 0xF),
 *         so the pipeline can skip masking for it.
 * Pixels outside the drawable area or the viewport are already cleared.
 */
typedef struct gm_mask {
	_Alignas(16) uint64_t fine[GM_TILE_QUADS];
	uint16_t coarse, full;
} gm_mask;

/*
 * Linear plane: value at pixel (x, y) of the tile, counted from the tile
 * origin, is  v + dx * x + dy * y.  v is the value at the centre of the
 * tile's first pixel. For quad (qx, qy), lane L:
 *     x = 2qx + (L >> 1),  y = 2qy + (L & 1)
 */
typedef struct gm_plane { float v, dx, dy; } gm_plane;

/*
 * Draw targets (MRT). Each slot is one attachment: a colour target, or the
 * depth/stencil buffer, in whatever order the pipeline was compiled for.
 * Formats (and so bytes per pixel) are compiled into the pipeline, so the
 * wrapper only deals in pixels.
 *
 * base points at the drawn layer and mip level, laid out in sawtooth order
 * with that level's own size (GM_STRIDE(width)). Attachments may differ in size: as in GL,
 * drawing is limited to the area they all cover (the smallest width and
 * height), and the viewport is clipped to that area too.
 */
typedef struct gm_attachment {
	uint8_t *base;                      /* NULL = empty slot (setTarget(id, null)) */
	uint32_t width, height;             /* of the drawn mip level, pixels */
} gm_attachment;

typedef struct gm_target {
	uint32_t n;                         /* slots in use, <= GM_MAX_TARGETS */
	gm_attachment att[GM_MAX_TARGETS];
	/* Viewport (Drawable.setViewport): surface (0,0)-(1,1) maps to this pixel
	 * rectangle, and nothing outside it is drawn. vw == 0 means the whole area. */
	int32_t vx, vy;
	uint32_t vw, vh;
} gm_target;

/*
 * Per-tile addressing, filled by the wrapper. For slot k:
 *   pix[k]  sawtooth pixel index of the tile origin: tile_y*S_k + 2*tile_x
 *           (S_k = GM_STRIDE of the slot's width)
 *   row[k]  pixels between quad rows: 2*S_k
 * Quad (qx, qy) of slot k starts at
 *     base[k] + (pix[k] + qy*row[k] + 4*qx) * BPP_k
 * with BPP_k a constant in the generated code. Empty slots have base NULL.
 */
typedef struct gm_tile {
	uint32_t x, y;                      /* tile origin, pixels (multiples of 32) */
	uint32_t n;
	uint8_t *base[GM_MAX_TARGETS];
	uint32_t pix[GM_MAX_TARGETS];
	uint32_t row[GM_MAX_TARGETS];
} gm_tile;

/*
 * ---- Stencil ----
 * Stencil state is a run-time value, not compiled into the pipeline. It's
 * Gamma's own encoding, 7 bits:
 *     state = (Drawable.mask >> 4 & 15) | (current stencil bit << 4)
 * Bits 0-3 are IF_SET, IF_UNSET, UNSET, SET (FLIP = UNSET|SET, NEVER =
 * IF_SET|IF_UNSET); bits 4-6 are the bit (0-7) that clearStencil() rotates
 * through. Like Gamma's GL path, only that bit is tested or written:
 *   - test:  IF_SET passes where the bit is 1, IF_UNSET where it's 0
 *   - write: SET / UNSET / FLIP the bit on every covered pixel, whether or
 *            not the stencil (or depth) test passed, unless the shader
 *            discards it. So a shader that can discard must still run on
 *            stencil-failed lanes when a write op is set.
 * The JS side passes 0 when the drawable has no stencil buffer, as Gamma
 * ignores the stencil flags then.
 *
 * The helpers work on one 2x2 quad of an 8-bit stencil buffer: in sawtooth
 * order its 4 bytes are contiguous, so a quad is one u32 with lane L in byte
 * L (little-endian). They are branch-free, and the same code works on a v128
 * holding 4 quads (16 lanes), since every step is per byte.
 */
enum {
	GM_ST_IF_SET = 1, GM_ST_IF_UNSET = 2, GM_ST_NEVER = 3,
	GM_ST_UNSET = 4, GM_ST_SET = 8, GM_ST_FLIP = 12,
	GM_ST_TEST = 3, GM_ST_OPS = 12,
};
#define GM_STENCIL_STATE(mask, bit) ((uint32_t)(((mask) >> 4 & 15) | ((bit) & 7) << 4))

/* 4-bit lane mask (a nibble of gm_mask.fine) -> 0xFF in each covered lane's byte */
static inline uint32_t gm_lane_bytes(uint32_t nib){
	return ((nib & 1) | (nib & 2) << 7 | (nib & 4) << 14 | (nib & 8) << 21) * 0xFFu;
}

/* Lanes (0xFF bytes) of stencil quad st that pass the test in state */
static inline uint32_t gm_stencil_test(uint32_t st, uint32_t state){
	const uint32_t bit = state >> 4 & 7;
	const uint32_t is_set = (st >> bit & 0x01010101u) * 0xFFu;
	const uint32_t want = 0u - (state & 1), avoid = 0u - (state >> 1 & 1);
	return (is_set | ~want) & (~is_set | ~avoid);
}

/* Stencil quad st after the write op in state, on lanes (0xFF bytes: covered and not discarded) */
static inline uint32_t gm_stencil_write(uint32_t st, uint32_t state, uint32_t lanes){
	const uint32_t m = (0x01010101u << (state >> 4 & 7)) & lanes;
	const uint32_t do_unset = 0u - (state >> 2 & 1), do_set = 0u - (state >> 3 & 1);
	/* SET: st | m = st ^ (m & ~st);  UNSET: st & ~m = st ^ (m & st);  FLIP (both): st ^ m */
	return st ^ (m & ((do_set & ~st) | (do_unset & st)));
}

/*
 * ---- Textures ----
 * There are no binding slots: a sampler is the address of a gm_texture, stored
 * as 4 bytes in the sprite's record or in the draw's bindings. The pixel format
 * is not here, as it's compiled into the pipeline for each sampler. The
 * rasteriser never reads this struct, only pipelines do.
 *
 * mip[i] points at level i: max(1, width >> i) x max(1, height >> i) pixels in
 * sawtooth order, with its layers one after the other, GM_LEVEL_PIXELS(w, h)
 * pixels each. Layer l of level i can thus be drawn to with
 *     base = mip[i] + l * GM_LEVEL_PIXELS(w, h) * BPP.
 * Only mip[0 .. mips) are read, so a descriptor may be allocated without the rest.
 * As in GL, a texture can't be sampled while it's drawn to.
 */
enum {
	/* Texture.options, same values as Gamma's. REPEAT wins over MIRRORED, neither = clamp to edge */
	GM_TEX_UPSCALE_SMOOTH = 1, GM_TEX_DOWNSCALE_SMOOTH = 2, GM_TEX_MIPMAP_SMOOTH = 4,
	GM_TEX_REPEAT_X = 8, GM_TEX_REPEAT_MIRRORED_X = 16,
	GM_TEX_REPEAT_Y = 32, GM_TEX_REPEAT_MIRRORED_Y = 64,
	GM_TEX_ANISOTROPY = 128,            /* up to 16 samples */
};
typedef struct gm_texture {
	uint32_t options;                   /* GM_TEX_*; other bits are ignored. Can change between draws */
	uint32_t width, height, layers;     /* of level 0, all >= 1 */
	uint32_t mips;                      /* levels in mip[], 1 .. GM_MAX_MIPS */
	float min_lod, max_lod;             /* Texture.setMipmapRange(), by default 0 and 65535 */
	const uint8_t *mip[GM_MAX_MIPS];
} gm_texture;

/*
 * Per-call fragment inputs.
 *
 * inv_w is 1/w (1 for affine drawables). Gamma's fragment shader defines
 * depth = 1/gl_FragCoord.w = w, and the depth buffer holds 1e-19/w, so both
 * come from this plane.
 *
 * planes[0 .. pos_dims) are pos.x, pos.y(, pos.z), then the geometry's
 * attributes. Interpolated components:
 *     perspective == 0: the plane gives the value directly
 *     perspective == 1: the plane gives value/w, so divide by inv_w per lane
 * perspective is fixed per draw (it's 1 for Drw2t3D/Drw3D, 0 for Drw2D/Drw3t2D)
 * and holds for every primitive type, so compile it into the pipeline rather
 * than testing it: with perspective, points also give value/w (v = value/w,
 * inv_w = 1/w). Flat and integer components never need dividing: dx = dy = 0
 * and v holds the provoking (last) vertex's raw 32 bits.
 */
typedef struct gm_frag {
	const uint8_t *sprite;              /* this sprite's record, packed by Gamma */
	const void *bindings;               /* per-draw data: textures, uniforms... */
	gm_plane inv_w;
	uint32_t perspective;
	uint32_t pos_dims;                  /* 2 or 3 */
	const gm_plane *planes;
	uint32_t n_planes;                  /* pos_dims + n_attrs */
	uint32_t stencil;                   /* 7-bit stencil state, see above (copied from gm_draw) */
	uint32_t front;                     /* gl_FrontFacing: 0 for triangles that are clockwise on screen, else 1 */
} gm_frag;

/*
 * JIT-compiled pipeline: shader + fixed-function state (blend, depth,
 * write masks) + the exact format of every slot. Stencil is not compiled in:
 * read frag->stencil. It writes all of
 * the shader's outputs (color0, color1, ...) and depth/stencil through
 * `tile`, for the pixels in `mask`.
 * Calls for one tile happen in draw order, never at the same time.
 */
typedef void (*gm_pipeline)(const gm_tile *tile, const gm_mask *mask, const gm_frag *frag);

typedef struct gm_geometry {
	const float *verts;                 /* per vertex: dims position components (local), then n_attrs 32-bit components */
	uint32_t dims;                      /* 2 (Geometry2D) or 3 (Geometry3D) */
	uint32_t first, count;              /* (sub)geometry range, in vertices */
	uint32_t stride;                    /* vertex stride, in 32-bit words (>= dims + n_attrs) */
	uint32_t type;                      /* GM_* primitive | GM_CW_ONLY / GM_CCW_ONLY */
	uint32_t n_attrs;
	uint64_t flat_mask;                 /* bit i: attribute i is FLAT or integer */
	uint32_t flags;                     /* GM_GEO_* */
	float min[3], max[3];               /* local bounding box of the vertices (z ignored for 2D), for culling sprites */
	/* Index buffer, if index_size isn't 0: first and count are then a range of
	 * indices, not vertices. As in WebGL2, the largest value of the type
	 * (0xFF, 0xFFFF, 0xFFFFFFFF) restarts the primitive. Other indices aren't
	 * checked, so they must be in range. */
	const void *indices;                /* aligned to index_size */
	uint32_t index_size;                /* bytes: 0 (not indexed), 1, 2 or 4 */
} gm_geometry;

typedef struct gm_draw {
	const uint8_t *sprites;             /* packed sprite records */
	uint32_t count;                     /* number of sprites */
	uint32_t stride;                    /* bytes per record */
	uint32_t mat_offset;                /* byte offset of the matrix in a record */
	uint32_t mat_floats;                /* 6, 8, 9 or 12, see the top of this file; must match geo->dims */
	const gm_geometry *geo;
	gm_pipeline pipeline;
	const void *bindings;
	uint32_t stencil;                   /* 7-bit stencil state: GM_STENCIL_STATE(mask, bit), 0 if no stencil buffer */
} gm_draw;

/* Pipelines have the wasm32 layout of the structs built in */
#if defined(__wasm32__) && !defined(__cplusplus)
#define GM_AT(type, field, offset) _Static_assert(__builtin_offsetof(type, field) == (offset), #type "." #field)
GM_AT(gm_mask, fine, 0);
GM_AT(gm_tile, x, 0); GM_AT(gm_tile, y, 4); GM_AT(gm_tile, base, 12); GM_AT(gm_tile, pix, 44); GM_AT(gm_tile, row, 76);
GM_AT(gm_frag, sprite, 0); GM_AT(gm_frag, bindings, 4); GM_AT(gm_frag, inv_w, 8); GM_AT(gm_frag, planes, 28); GM_AT(gm_frag, stencil, 36); GM_AT(gm_frag, front, 40);
GM_AT(gm_texture, options, 0); GM_AT(gm_texture, width, 4); GM_AT(gm_texture, height, 8); GM_AT(gm_texture, layers, 12);
GM_AT(gm_geometry, flat_mask, 32); GM_AT(gm_geometry, flags, 40); GM_AT(gm_geometry, min, 44); GM_AT(gm_geometry, indices, 68); GM_AT(gm_geometry, index_size, 72);
_Static_assert(sizeof(gm_geometry) == 80 && sizeof(gm_draw) == 36 && sizeof(gm_target) == 116, "sizes");
GM_AT(gm_texture, mips, 16); GM_AT(gm_texture, min_lod, 20); GM_AT(gm_texture, max_lod, 24); GM_AT(gm_texture, mip, 28);
#undef GM_AT
#endif

/* Rasterise draws[0..n_draws) into the tile at pixel (tile_x, tile_y). */
void gm_raster_tile(const gm_target *target, uint32_t tile_x, uint32_t tile_y,
                    const gm_draw *draws, uint32_t n_draws);

/* The parts of a pass with bins, see gm_pass. First gm_bin_block() for each block of GM_BIN_SPRITES sprites, then the tiles */
void gm_bin_block(const gm_target *target, const gm_draw *draws, uint32_t n_draws, void *bins, uint32_t block);
void gm_raster_bins(const gm_target *target, uint32_t tile_x, uint32_t tile_y,
                    const gm_draw *draws, uint32_t n_draws, const void *bins, uint32_t blocks);

/* The area that every attachment covers. Returns 0 if there is nothing to draw into. */
int gm_target_area(const gm_target *target, uint32_t *width, uint32_t *height);

/*
 * ---- Command lists (gm_work.c) ----
 * Draw passes, clears, uploads, mipmap generation and readback, run by many
 * threads but with the result of running them one after the other.
 *
 * Every worker calls gm_run() with the same arguments. They split each command
 * between them (tiles, or bands of rows), and none starts on a command before
 * the previous one is completely done. gm_run() returns when the whole list is
 * done. So if all workers get the same lists in the same order, e.g. each by
 * postMessage, the lists are in order too. A worker that comes late only finds
 * less to do.
 *
 * Until every worker has returned from gm_run(), don't change or free what the
 * list refers to: commands, draws, sprites, bindings, linear pixels, and also
 * texture descriptors. To change Texture.options between two draws in flight,
 * point the second at a copy of the descriptor. A list can't be run twice
 * without resetting next and done to 0.
 *
 * Workers wait with memory.atomic.wait32, which browsers don't allow on the
 * main thread. If a worker traps, the others wait for it forever.
 */
enum { GM_CMD_PASS = 0, GM_CMD_UPLOAD = 1, GM_CMD_MIPMAPS = 2, GM_CMD_CLEAR = 3, GM_CMD_READ = 4 };

/*
 * Draw into all tiles of a target (those that the viewport touches).
 * With bins, the workers first find out which sprites touch which tiles.
 * Without, every tile goes through all sprites, which is only better for a few
 * of them. bins is GM_BINS_SIZE() bytes for the sum of all draws' counts and the
 * result of gm_target_area(), aligned to 8, with any contents.
 */
enum { GM_BIN_SPRITES = 512 };
#define GM_BINS_SIZE(sprites, w, h) ((((uintptr_t)(sprites) + GM_BIN_SPRITES - 1) / GM_BIN_SPRITES) * (GM_BIN_SPRITES / 8) \
	* (((w) + GM_TILE - 1) / GM_TILE + ((h) + GM_TILE - 1) / GM_TILE))
typedef struct gm_pass {
	const gm_target *target;
	const gm_draw *draws;
	uint32_t n_draws;
	void *bins;                         /* or NULL */
} gm_pass;

/* Part of a level. y = 0 is the bottom row */
typedef struct gm_box { uint32_t x, y, layer, w, h, layers; } gm_box;

/*
 * Copy linear pixels into a w x h x layers box of one level of a texture
 * (pasteData(), paste()). Row y of layer l, counted from the box's first, is at
 *     src + l * src_layer + y * src_row
 * with no alignment needed. y = 0 is the bottom row: if the source has its top
 * row first, point src at its last row and make src_row negative.
 * A box outside of the level does nothing, as in GL.
 *
 * Pixels are copied as they are, up to the smaller of both sizes. So
 *     src_bpp 3, 6, 12 -> dst_bpp 4, 8, 16   RGB data into rgb formats
 *     src_bpp 4 -> dst_bpp 1, 2, 4           RGBA images into R, RG, RGB, RGBA
 */
enum {
	GM_UPLOAD_PREMULTIPLY = 1,          /* multiply colour by alpha first (src_bpp 4: RGBA8) */
	GM_UPLOAD_FLOAT = 2,                /* with GM_UPLOAD_TO: the source is src_bpp / 4 floats */
};
/* Flag: convert to a format that isn't the source's, from RGBA8 (src_bpp 4) or floats. Missing channels are 0, alpha 1 */
#define GM_UPLOAD_TO(fmt) (((uint32_t)(fmt) + 1u) << 8)
typedef struct gm_upload {
	const gm_texture *tex;
	uint32_t level;
	uint32_t dst_bpp;                   /* bytes per pixel of the texture: 1, 2, 4, 8 or 16 */
	gm_box box;
	const uint8_t *src;
	int32_t src_row, src_layer;         /* bytes */
	uint32_t src_bpp;                   /* 1 to 16 */
	uint32_t flags;                     /* GM_UPLOAD_* */
} gm_upload;

/*
 * The opposite (readData(), or showing the canvas): copy a box of a level to
 * linear pixels. dst, dst_row and dst_layer are as src, src_row and src_layer
 * of gm_upload, so make dst_row negative to get the top row first. Only the
 * pixels are written, not gaps between rows.
 *
 * Pixels are copied as they are. A smaller dst_bpp drops the last bytes:
 *     src_bpp 4, 8, 16 -> dst_bpp 3, 6, 12   rgb formats to RGB data
 *     src_bpp 8 -> dst_bpp 4                 depth of DEPTH32F_STENCIL
 * and with a larger one, the rest is 0.
 *
 * To show a target without gm_texture, make one for it, with 1 level. For a
 * canvas without an alpha channel, use rgb8unorm (4 bytes) and clear it with
 * alpha 1: pipelines leave the unused byte alone, so it's read back as 255.
 */
enum {
	/* Divide colour by alpha (src_bpp 4: RGBA8), as for ImageData. Where a channel is above alpha, e.g. after
	 * additive blending, that channel is used as alpha, so the colour isn't lost */
	GM_READ_UNPREMULTIPLY = 1,
	GM_READ_FLOAT = 2,                  /* 16-bit floats to dst_bpp / 4 32-bit ones */
};
typedef struct gm_read {
	const gm_texture *tex;
	uint32_t level;
	uint32_t src_bpp;                   /* bytes per pixel of the texture: 1, 2, 4, 8 or 16 */
	gm_box box;
	uint8_t *dst;
	int32_t dst_row, dst_layer;         /* bytes */
	uint32_t dst_bpp;                   /* 1 to 16 */
	uint32_t flags;                     /* GM_READ_* */
} gm_read;

/*
 * Generate levels 1 .. tex->mips-1 of all layers from level 0 (genMipmaps()).
 * Box filter; for odd sizes, with the weights that cover the whole level.
 * Integer and depth formats have none, as in GL.
 */
enum {
	/* 1, 2 or 4 channels, by bpp */
	GM_FMT_UNORM8 = 0, GM_FMT_FLOAT16 = 1, GM_FMT_FLOAT32 = 2,
	GM_FMT_RGB565 = 3, GM_FMT_RGBA4 = 4, GM_FMT_RGB5_A1 = 5,          /* bpp 2 */
	GM_FMT_RGB10_A2 = 6, GM_FMT_R11F_G11F_B10F = 7, GM_FMT_RGB9_E5 = 8, /* bpp 4 */
	/* Only for gm_clear: bpp 4, 8 and 1 */
	GM_FMT_DEPTH32F = 9, GM_FMT_DEPTH32F_STENCIL8 = 10, GM_FMT_STENCIL8 = 11,
};
typedef struct gm_mipmaps {
	const gm_texture *tex;
	uint32_t format;                    /* GM_FMT_* */
	uint32_t bpp;                       /* bytes per pixel */
} gm_mipmaps;

/*
 * Clear the attachments of a target (Drawable.clear(), clearStencil()). As in
 * Gamma, the viewport doesn't matter: it clears the area that they all cover.
 */
enum {
	GM_CLEAR_R = 1, GM_CLEAR_G = 2, GM_CLEAR_B = 4, GM_CLEAR_A = 8, /* same as Gamma's mask */
	GM_CLEAR_DEPTH = 256,                                           /* same */
	GM_CLEAR_STENCIL = 512,                                         /* all 8 bits, to 0 */
};
typedef struct gm_clear {
	const gm_target *target;
	uint32_t mask;                      /* GM_CLEAR_* */
	float color[4];                     /* clamped to what the format can hold */
	float depth;                        /* as it's stored: 1e-19 / distance, so 0 for Infinity */
	/* Format of each slot of the target. bpp 0 leaves it unchanged, e.g. for integer targets */
	struct { uint32_t format, bpp; } slot[GM_MAX_TARGETS];
} gm_clear;

typedef struct gm_cmd {
	uint32_t kind;                      /* GM_CMD_* */
	uint32_t next, done;                /* must be 0 at first: parts taken and finished, used atomically */
	union {
		const gm_pass *pass;
		const gm_upload *upload;
		const gm_mipmaps *mipmaps;
		const gm_clear *clear;
		const gm_read *read;
	};
} gm_cmd;

void gm_run(gm_cmd *cmds, uint32_t n);

#endif
