/***************************************************************************
 * Copyright (c) Johan Mabille, Sylvain Corlay, Wolf Vollprecht and         *
 * Martin Renou                                                             *
 * Copyright (c) QuantStack                                                 *
 * Copyright (c) Serge Guelton                                              *
 * Copyright (c) Marco Barbone                                              *
 *                                                                          *
 * Distributed under the terms of the BSD 3-Clause License.                 *
 *                                                                          *
 * The full license is in the file LICENSE, distributed with this software. *
 ****************************************************************************/

#ifndef XSIMD_BMI2_SSE2_REGISTER_HPP
#define XSIMD_BMI2_SSE2_REGISTER_HPP

#include "./xsimd_sse2_register.hpp"

namespace xsimd
{
    template <typename arch>
    struct bmi2;

    /**
     * @ingroup architectures
     *
     * SSE2 + BMI2 instructions
     */
    template <>
    struct bmi2<sse2> : sse2
    {
        static constexpr bool supported() noexcept { return XSIMD_WITH_BMI2 && XSIMD_WITH_SSE2; }
        static constexpr bool available() noexcept { return true; }
        static constexpr char const* name() noexcept { return "bmi2+sse2"; }
    };

#if XSIMD_WITH_BMI2 && XSIMD_WITH_SSE2

    namespace types
    {
        XSIMD_DECLARE_SIMD_REGISTER_ALIAS(bmi2<sse2>, sse2);
    }
#endif
}
#endif
