/***************************************************************************
 * Copyright (c) Johan Mabille, Sylvain Corlay, Wolf Vollprecht and         *
 * Martin Renou                                                             *
 * Copyright (c) QuantStack                                                 *
 * Copyright (c) Serge Guelton                                              *
 *                                                                          *
 * Distributed under the terms of the BSD 3-Clause License.                 *
 *                                                                          *
 * The full license is in the file LICENSE, distributed with this software. *
 ****************************************************************************/

#ifndef XSIMD_SSE3_REGISTER_HPP
#define XSIMD_SSE3_REGISTER_HPP

#include "./xsimd_bmi2_sse2_register.hpp"
#include "./xsimd_sse2_register.hpp"

#if XSIMD_WITH_SSE3
#include <pmmintrin.h>
#endif

namespace xsimd
{
    /**
     * @ingroup architectures
     *
     * SSE3 instructions
     */
    // BMI2 adds scalar instructions only, so one bmi2<sse2> level under the
    // 128-bit SSE family is enough: its kernels are only registered when
    // XSIMD_WITH_BMI2, so without BMI2 this base is transparent.
    struct sse3 : bmi2<sse2>
    {
        static constexpr bool supported() noexcept { return XSIMD_WITH_SSE3; }
        static constexpr bool available() noexcept { return true; }
        static constexpr char const* name() noexcept { return "sse3"; }
    };

#if XSIMD_WITH_SSE3

#if !XSIMD_WITH_SSE2
#error "architecture inconsistency: sse3 requires sse2"
#endif

    namespace types
    {

        XSIMD_DECLARE_SIMD_REGISTER_ALIAS(sse3, sse2);
    }
#endif
}

#endif
