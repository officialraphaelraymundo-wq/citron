#include "private_words.glsl"

// A 256-channel Q8 head stores 64 words of codes followed by eight FP16 scales.
const uint Q8_HEAD_WORDS = 68u;
const uint Q8_SCALE_OFFSET = 64u;
// A 256-channel Q4 head stores 32 words of 4-bit codes (eight channels per
// word, offset by 8) followed by the same eight FP16 scales.
const uint Q4_HEAD_WORDS = 36u;
const uint Q4_SCALE_OFFSET = 32u;

float cache_scale(uint head,uint block) {
    return unpackHalf2x16(private_words[head+Q8_SCALE_OFFSET+block/2])[block%2];
}

float cache_value(uint head,uint channel) {
    int packed=int(private_words[head+channel/4]);
    return cache_scale(head,channel/32)*float(bitfieldExtract(packed,int(channel%4)*8,8));
}

float q4_scale(uint head,uint block) {
    return unpackHalf2x16(private_words[head+Q4_SCALE_OFFSET+block/2])[block%2];
}

float q4_code(uint word,uint i) { return float(int(bitfieldExtract(word,int(i)*4,4))-8); }

float q4_value(uint head,uint channel) {
    return q4_scale(head,channel/32)*q4_code(private_words[head+channel/8],channel%8);
}

// Variants built with KV_K4 or KV_V4 read 4-bit keys or values
// (--kv-cache-k q4, --kv-cache-v q4).
#ifdef KV_K4
const uint K_HEAD_WORDS = Q4_HEAD_WORDS;
const uint K_SCALE_OFFSET = Q4_SCALE_OFFSET;
float k_scale(uint head,uint block) { return q4_scale(head,block); }
float k_value(uint head,uint channel) { return q4_value(head,channel); }
#else
const uint K_HEAD_WORDS = Q8_HEAD_WORDS;
const uint K_SCALE_OFFSET = Q8_SCALE_OFFSET;
float k_scale(uint head,uint block) { return cache_scale(head,block); }
float k_value(uint head,uint channel) { return cache_value(head,channel); }
#endif
#ifdef KV_V4
const uint V_HEAD_WORDS = Q4_HEAD_WORDS;
const uint V_SCALE_OFFSET = Q4_SCALE_OFFSET;
float v_value(uint head,uint channel) { return q4_value(head,channel); }
#else
const uint V_HEAD_WORDS = Q8_HEAD_WORDS;
const uint V_SCALE_OFFSET = Q8_SCALE_OFFSET;
float v_value(uint head,uint channel) { return cache_value(head,channel); }
#endif
