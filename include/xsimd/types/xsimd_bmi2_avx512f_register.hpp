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

#ifndef XSIMD_BMI2_AVX512F_REGISTER_HPP
#define XSIMD_BMI2_AVX512F_REGISTER_HPP

#include "./xsimd_avx512f_register.hpp"

namespace xsimd
{
    template <typename arch>
    struct bmi2;

    /**
     * @ingroup architectures
     *
     * AVX512F + BMI2 instructions
     */
    template <>
    struct bmi2<avx512f> : avx512f
    {
        static constexpr bool supported() noexcept { return XSIMD_WITH_BMI2 && XSIMD_WITH_AVX512F; }
        static constexpr bool available() noexcept { return true; }
        static constexpr char const* name() noexcept { return "bmi2+avx512f"; }
    };

#if XSIMD_WITH_BMI2 && XSIMD_WITH_AVX512F

    namespace types
    {
        template <class T>
        struct get_bool_simd_register<T, bmi2<avx512f>>
        {
            using type = simd_avx512_bool_register<T>;
        };

        XSIMD_DECLARE_SIMD_REGISTER_ALIAS(bmi2<avx512f>, avx512f);
    }
#endif
}
#endif
