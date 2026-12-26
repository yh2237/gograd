#define UnaryRoot "UAV(u0), UAV(u1), UAV(u2), UAV(u3), RootConstants(num32BitConstants=6, b0)"
#define AttnRoot "SRV(t0), SRV(t1), SRV(t2), SRV(t3), UAV(u0), RootConstants(num32BitConstants=16, b0)"

RWStructuredBuffer<uint> inputBits : register(u0);
RWStructuredBuffer<uint> outputBits : register(u1);
RWStructuredBuffer<uint> biasBits : register(u2);
RWStructuredBuffer<uint> residualBits : register(u3);

StructuredBuffer<float> attnQ : register(t0);
StructuredBuffer<float> attnK : register(t1);
StructuredBuffer<float> attnV : register(t2);
StructuredBuffer<float> attnMask : register(t3);

cbuffer UnaryArgs : register(b0) {
    uint count;
    uint parameter;
    uint extra;
    uint rowStride;
    uint option;
    uint powUpper;
    uint attnFlags;
    int attnMaskOffset;
    int attnMaskStride0;
    int attnMaskStride1;
    int attnMaskStride2;
    int attnMaskStride3;
    uint attnReserved0;
    uint attnReserved1;
    uint attnReserved2;
    uint attnReserved3;
};

static const uint signBit = 0x80000000u;
static const uint one = 0x3f800000u;
static const uint infinity = 0x7f800000u;
static const uint quietNaN = 0x7fc00000u;
static const uint smallestNormal = 0x00800000u;

// Integer comparisons preserve subnormals and put -0 before +0.
uint ordered(uint bits) {
    return bits ^ (asint(bits) < 0 ? 0xffffffffu : signBit);
}

[RootSignature(UnaryRoot)]
[numthreads(256, 1, 1)]
void clampMain(uint3 thread : SV_DispatchThreadID) {
    uint i = thread.x + thread.y * rowStride;
    if (i >= count) return;

    uint bits = inputBits[i];
    if ((bits & ~signBit) <= infinity) {
        bits = ordered(bits) < ordered(parameter) ? parameter : bits;
        bits = ordered(bits) > ordered(extra) ? extra : bits;
    }
    outputBits[i] = bits;
}

uint powMagnitude(uint magnitude, float exponent) {
    float x = asfloat(magnitude);
    float logMagnitude;
    if (magnitude < smallestNormal) {
        // Arithmetic flushes subnormals, so use the mantissa in units of 2^-149.
        logMagnitude = log2(float(magnitude)) - 149.0;
    } else if (abs(exponent) > 128.0 && x >= 0.625 && x <= 1.5) {
        // log2(x) = 2 * log2(e) * atanh((x - 1) / (x + 1)).
        float u = (x - 1.0) / (x + 1.0);
        float u2 = u * u;
        float series = 1.0 / 9.0 + u2 / 11.0;
        series = 1.0 / 7.0 + u2 * series;
        series = 1.0 / 5.0 + u2 * series;
        series = 1.0 / 3.0 + u2 * series;
        logMagnitude = (2.8853900817779268 * u) * (1.0 + u2 * series);
    } else {
        logMagnitude = log2(x);
    }
    float power = exponent * logMagnitude;
    // Subnormal values and the smallest normal exponent share units of 2^-149.
    bool scaleUp = power < -125.0;
    float result = exp2(scaleUp ? power + 149.0 : power);
    return scaleUp ? max(1u, uint(round(result))) : min(infinity - 1, asuint(result));
}

uint powBits(uint bits, uint exponentBits, uint exponentClass) {
    uint magnitude = bits & ~signBit;
    uint exponentMagnitude = exponentBits & ~signBit;
    bool inverse = (exponentBits & signBit) != 0;
    uint sign = exponentClass == 2 ? bits & signBit : 0;
    uint result = quietNaN;
    if (bits == one) {
        result = one;
    } else if (magnitude <= infinity && exponentMagnitude <= infinity) {
        if (exponentMagnitude == infinity) {
            result = (magnitude > one) != inverse ? infinity : 0;
            if (magnitude == one) result = one;
        } else if (magnitude == 0) {
            result = sign | (inverse ? infinity : 0);
        } else if (magnitude == infinity) {
            result = sign | (inverse ? 0 : infinity);
        } else if ((bits & signBit) == 0 || exponentClass != 0) {
            if (magnitude == one || exponentMagnitude < smallestNormal) {
                result = sign | one;
            } else if (magnitude < option) {
                result = sign | (inverse ? infinity : 0);
            } else if (magnitude >= powUpper) {
                result = sign | (inverse ? 0 : infinity);
            } else {
                result = sign | powMagnitude(magnitude, asfloat(exponentBits));
            }
        }
    }
    return result;
}

[RootSignature(UnaryRoot)]
[numthreads(256, 1, 1)]
void powMain(uint3 thread : SV_DispatchThreadID) {
    uint i = thread.x + thread.y * rowStride;
    if (i < count) outputBits[i] = powBits(inputBits[i], parameter, extra);
}

groupshared uint rowMaxima[256];
groupshared float rowSums[256];

[RootSignature(UnaryRoot)]
[numthreads(256, 1, 1)]
void logSoftmaxMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint lanesPerRow = option;
    uint rowsPerGroup = 256 / lanesPerRow;
    uint row = group.x * rowsPerGroup + group.y * rowStride + lane / lanesPerRow;
    bool active = row < parameter;
    if (extra == 1) {
        if (active) outputBits[row] = (inputBits[row] & ~signBit) < infinity ? 0 : quietNaN;
        return;
    }

    uint rowLane = lane % lanesPerRow;
    uint start = row * extra;
    const uint negativeInfKey = ordered(signBit | infinity);
    const uint positiveInfKey = ordered(infinity);
    uint maxKey = negativeInfKey;
    if (active) {
        for (uint c = rowLane; c < extra; c += lanesPerRow) {
            uint bits = inputBits[start + c];
            uint value = (bits & ~signBit) > infinity ? positiveInfKey : ordered(bits);
            maxKey = max(maxKey, value);
        }
    }
    if (lanesPerRow > 1) {
        rowMaxima[lane] = maxKey;
        GroupMemoryBarrierWithGroupSync();
        for (uint maxStride = lanesPerRow / 2; maxStride > 0; maxStride >>= 1) {
            if (rowLane < maxStride) rowMaxima[lane] = max(rowMaxima[lane], rowMaxima[lane + maxStride]);
            GroupMemoryBarrierWithGroupSync();
        }
        maxKey = rowMaxima[lane - rowLane];
    }

    bool valid = maxKey > negativeInfKey && maxKey < positiveInfKey;
    float maximum = asfloat(maxKey ^ ((maxKey & signBit) != 0 ? signBit : 0xffffffffu));
    float sum = 0.0;
    if (valid) {
        for (uint sumCol = rowLane; sumCol < extra; sumCol += lanesPerRow) {
            sum += exp(asfloat(inputBits[start + sumCol]) - maximum);
        }
    }
    if (lanesPerRow > 1) {
        rowSums[lane] = sum;
        GroupMemoryBarrierWithGroupSync();
        for (uint sumStride = lanesPerRow / 2; sumStride > 0; sumStride >>= 1) {
            if (rowLane < sumStride) rowSums[lane] += rowSums[lane + sumStride];
            GroupMemoryBarrierWithGroupSync();
        }
        sum = rowSums[lane - rowLane];
    }

    if (active) {
        float normalizer = log(sum);
        for (uint outCol = rowLane; outCol < extra; outCol += lanesPerRow) {
            precise float result = (asfloat(inputBits[start + outCol]) - maximum) - normalizer;
            outputBits[start + outCol] = valid ? asuint(result) : quietNaN;
        }
    }
}

[RootSignature(UnaryRoot)]
[numthreads(256, 1, 1)]
void log1pMain(uint3 thread : SV_DispatchThreadID) {
    uint i = thread.x + thread.y * rowStride;
    if (i >= count) return;
    uint bits = inputBits[i];
    uint mag = bits & ~signBit;
    if (mag > infinity) {
        outputBits[i] = quietNaN;
        return;
    }
    if (mag == 0) {
        outputBits[i] = bits;
        return;
    }
    if (mag == infinity) {
        outputBits[i] = (bits & signBit) != 0 ? quietNaN : infinity;
        return;
    }
    float v = asfloat(bits);
    if (v < -1.0) {
        outputBits[i] = quietNaN;
    } else if (v == -1.0) {
        outputBits[i] = signBit | infinity;
    } else if (abs(v) < 1e-4) {
        outputBits[i] = asuint(v * (1.0 + v * (-0.5 + v * (1.0 / 3.0))));
    } else {
        float s = 1.0 + v;
        outputBits[i] = asuint(s == 1.0 ? v : log(s) * (v / (s - 1.0)));
    }
}

[RootSignature(UnaryRoot)]
[numthreads(256, 1, 1)]
void expm1Main(uint3 thread : SV_DispatchThreadID) {
    uint i = thread.x + thread.y * rowStride;
    if (i >= count) return;
    uint bits = inputBits[i];
    uint mag = bits & ~signBit;
    if (mag > infinity) {
        outputBits[i] = quietNaN;
        return;
    }
    if (mag == 0) {
        outputBits[i] = bits;
        return;
    }
    if (mag == infinity) {
        outputBits[i] = (bits & signBit) != 0 ? asuint(-1.0) : infinity;
        return;
    }
    float v = asfloat(bits);
    if (v < -25.0) {
        outputBits[i] = asuint(-1.0);
    } else if (v > 88.722839) {
        outputBits[i] = infinity;
    } else if (abs(v) < 0.1) {
        outputBits[i] = asuint(v * (1.0 + v * (0.5 + v * (1.0 / 6.0 + v * (1.0 / 24.0 + v / 120.0)))));
    } else {
        outputBits[i] = asuint(exp(v) - 1.0);
    }
}

float erfApprox(float v) {
    float res = v;
    if (!isnan(v)) {
        float av = abs(v);
        if (av > 6.0) {
            res = v < 0.0 ? -1.0 : 1.0;
        } else {
            float t = 1.0 / (1.0 + 0.3275911 * av);
            float e = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-av * av);
            res = v < 0.0 ? -e : e;
        }
    }
    return res;
}

[RootSignature(UnaryRoot)]
[numthreads(256, 1, 1)]
void biasGeluMain(uint3 thread : SV_DispatchThreadID) {
    uint i = thread.x + thread.y * rowStride;
    if (i >= count) return;
    float v = asfloat(inputBits[i]) + asfloat(biasBits[i % parameter]);
    if (v > 10.0) { outputBits[i] = asuint(v); return; }
    if (v < -10.0) { outputBits[i] = 0; return; }
    outputBits[i] = asuint(0.5 * v * (1.0 + erfApprox(v * 0.7071067812)));
}

[RootSignature(UnaryRoot)]
[numthreads(256, 1, 1)]
void biasResidualMain(uint3 thread : SV_DispatchThreadID) {
    uint i = thread.x + thread.y * rowStride;
    if (i >= count) return;
    precise float sum = asfloat(inputBits[i]) + asfloat(biasBits[i % parameter]);
    outputBits[i] = asuint(sum + asfloat(residualBits[i]));
}

[RootSignature(UnaryRoot)]
[numthreads(256, 1, 1)]
void geluMain(uint3 thread : SV_DispatchThreadID) {
    uint i = thread.x + thread.y * rowStride;
    if (i >= count) return;
    float v = asfloat(inputBits[i]);
    if (v > 10.0) { outputBits[i] = asuint(v); return; }
    if (v < -10.0) { outputBits[i] = 0; return; }
    float inner = 0.7978845608 * (v + 0.044715 * v * v * v);
    outputBits[i] = asuint(0.5 * v * (1.0 + tanh(inner)));
}

[RootSignature(UnaryRoot)]
[numthreads(256, 1, 1)]
void siluMain(uint3 thread : SV_DispatchThreadID) {
    uint i = thread.x + thread.y * rowStride;
    if (i >= count) return;
    uint bits = inputBits[i];
    if ((bits & ~signBit) > infinity) { outputBits[i] = quietNaN; return; }
    float v = asfloat(bits);
    float s = v >= 0.0 ? 1.0 / (1.0 + exp(-v)) : exp(v) / (1.0 + exp(v));
    outputBits[i] = asuint(v * s);
}

[RootSignature(UnaryRoot)]
[numthreads(256, 1, 1)]
void leakyReluMain(uint3 thread : SV_DispatchThreadID) {
    uint i = thread.x + thread.y * rowStride;
    if (i >= count) return;
    float v = asfloat(inputBits[i]);
    float slope = asfloat(parameter);
    outputBits[i] = asuint(v > 0.0 ? v : v * slope);
}

[RootSignature(UnaryRoot)]
[numthreads(256, 1, 1)]
void eluMain(uint3 thread : SV_DispatchThreadID) {
    uint i = thread.x + thread.y * rowStride;
    if (i >= count) return;
    uint bits = inputBits[i];
    if ((bits & ~signBit) > infinity) { outputBits[i] = quietNaN; return; }
    float v = asfloat(bits);
    float alpha = asfloat(parameter);
    if (v > 0.0) { outputBits[i] = bits; return; }
    if (v < -25.0) { outputBits[i] = asuint(-alpha); return; }
    outputBits[i] = asuint(alpha * (exp(v) - 1.0));
}

[RootSignature(UnaryRoot)]
[numthreads(256, 1, 1)]
void rmsNormMain(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint lanesPerRow = option;
    uint rowsPerGroup = 256 / lanesPerRow;
    uint row = group.x * rowsPerGroup + group.y * rowStride + lane / lanesPerRow;
    bool active = row < parameter;
    uint rowLane = lane % lanesPerRow;
    uint start = row * extra;
    float sq = 0.0;
    if (active) {
        for (uint c = rowLane; c < extra; c += lanesPerRow) {
            float v = asfloat(inputBits[start + c]);
            sq += v * v;
        }
    }
    if (lanesPerRow > 1) {
        rowSums[lane] = sq;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = lanesPerRow / 2; stride > 0; stride >>= 1) {
            if (rowLane < stride) rowSums[lane] += rowSums[lane + stride];
            GroupMemoryBarrierWithGroupSync();
        }
        sq = rowSums[lane - rowLane];
    }
    if (active) {
        float inv = rsqrt(sq / float(extra) + asfloat(powUpper));
        for (uint outCol = rowLane; outCol < extra; outCol += lanesPerRow) {
            float v = asfloat(inputBits[start + outCol]);
            float w = asfloat(biasBits[outCol]);
            outputBits[start + outCol] = asuint(v * inv * w);
        }
    }
}

[RootSignature(UnaryRoot)]
[numthreads(256, 1, 1)]
void ropeMain(uint3 thread : SV_DispatchThreadID) {
    uint i = thread.x + thread.y * rowStride;
    if (i >= count) return;
    uint halfDim = extra;
    uint d = i % halfDim;
    uint tmp = i / halfDim;
    uint pos = tmp % parameter;
    uint bh = tmp / parameter;
    uint base = (bh * parameter + pos) * (2u * halfDim);
    float angle = float(pos + option) * exp(-asfloat(powUpper) * float(d) / float(halfDim));
    float s, c;
    sincos(angle, s, c);
    float x0 = asfloat(inputBits[base + d]);
    float x1 = asfloat(inputBits[base + halfDim + d]);
    outputBits[base + d] = asuint(x0 * c - x1 * s);
    outputBits[base + halfDim + d] = asuint(x1 * c + x0 * s);
}

[RootSignature(UnaryRoot)]
[numthreads(256, 1, 1)]
void embeddingMain(uint3 thread : SV_DispatchThreadID) {
    uint i = thread.x + thread.y * option;
    if (i >= count) return;
    uint row = i / extra;
    uint col = i - row * extra;
    int id = asint(biasBits[row]);
    outputBits[i] = (id < 0 || uint(id) >= parameter) ? 0u : inputBits[uint(id) * extra + col];
}

groupshared float ssum[64];

[RootSignature(AttnRoot)]
[numthreads(64, 1, 1)]
void attentionMain(uint3 group : SV_GroupID, uint tid : SV_GroupIndex) {
    uint heads = count;
    uint queries = parameter;
    uint keys = extra;
    uint headDim = rowStride;
    uint valueDim = option;
    float scale = asfloat(powUpper);

    uint qRow = group.x;
    uint h = group.y;
    uint b = group.z;
    uint bh = b * heads + h;
    uint qBase = (bh * queries + qRow) * headDim;
    uint kBase = bh * keys * headDim;
    uint vBase = bh * keys * valueDim;
    uint outBase = (bh * queries + qRow) * valueDim;

    uint maxKey = keys;
    if ((attnFlags & 1u) != 0u) {
        int causalEnd = int(qRow) + int(keys) - int(queries) + 1;
        maxKey = uint(clamp(causalEnd, 0, int(keys)));
    }
    bool hasMask = (attnFlags & 2u) != 0u;
    float negativeInf = asfloat(0xff800000u);

    float m = negativeInf;
    float l = 0.0;
    float acc[8];
    [unroll]
    for (int initIdx = 0; initIdx < 8; ++initIdx) acc[initIdx] = 0.0;

    for (uint kIdx = 0; kIdx < maxKey; ++kIdx) {
        float dot = 0.0;
        for (uint d = tid; d < headDim; d += 64) {
            dot += attnQ[qBase + d] * attnK[kBase + kIdx * headDim + d];
        }
        ssum[tid] = dot;
        GroupMemoryBarrierWithGroupSync();
        for (uint stride = 32; stride > 0; stride >>= 1) {
            if (tid < stride) ssum[tid] += ssum[tid + stride];
            GroupMemoryBarrierWithGroupSync();
        }
        float score = ssum[0] * scale;
        GroupMemoryBarrierWithGroupSync();
        if (hasMask) {
            int maskIndex = int(attnMaskOffset)
                + int(b) * attnMaskStride0
                + int(h) * attnMaskStride1
                + int(qRow) * attnMaskStride2
                + int(kIdx) * attnMaskStride3;
            score += attnMask[uint(maskIndex)];
        }
        if (score != negativeInf) {
            float alpha = 1.0;
            float p = 1.0;
            if (m == negativeInf) {
                m = score;
                l = 1.0;
                alpha = 0.0;
            } else if (score > m) {
                alpha = exp(m - score);
                l = l * alpha + 1.0;
                m = score;
            } else {
                p = exp(score - m);
                l += p;
            }
            [unroll]
            for (int accIdx = 0; accIdx < 8; ++accIdx) {
                uint c = tid + uint(accIdx) * 64u;
                if (c < valueDim) {
                    acc[accIdx] = acc[accIdx] * alpha + p * attnV[vBase + kIdx * valueDim + c];
                }
            }
        }
    }
    [unroll]
    for (int outIdx = 0; outIdx < 8; ++outIdx) {
        uint c = tid + uint(outIdx) * 64u;
        if (c < valueDim) {
            inputBits[outBase + c] = asuint(acc[outIdx] / l);
        }
    }
}
