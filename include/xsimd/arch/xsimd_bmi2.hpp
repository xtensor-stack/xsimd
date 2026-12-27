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

#ifndef XSIMD_BMI2_HPP
#define XSIMD_BMI2_HPP

#include "../types/xsimd_bmi2_avx512f_register.hpp"

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace xsimd
{
    namespace kernel
    {
        using namespace types;

        namespace detail
        {
            // PDEP and PEXT take 32-bit operands, and 64-bit operands on x86-64 only.
            // Other lane types fall back to the common kernels.
#if defined(__x86_64__) || defined(_M_X64)
            template <class T>
            using enable_bmi2_t = std::enable_if_t<std::is_integral_v<T> && (sizeof(T) == 4 || sizeof(T) == 8)>;
#else
            template <class T>
            using enable_bmi2_t = std::enable_if_t<std::is_integral_v<T> && sizeof(T) == 4>;
#endif

            // Applies op to each lane of x and m.
            template <class T, class A, class Op, std::size_t... Is>
            XSIMD_INLINE batch<T, A> bmi2_apply(batch<T, A> const& x, batch<T, A> const& m, Op op, std::index_sequence<Is...>) noexcept
            {
                using U = as_unsigned_integer_t<T>;
                using B = batch<U, A>;
                alignas(A::alignment()) std::array<U, B::size> values, masks;
                xsimd::bitwise_cast<U>(x).store_aligned(values.data());
                xsimd::bitwise_cast<U>(m).store_aligned(masks.data());
                return xsimd::bitwise_cast<T>(B { static_cast<U>(op(values[Is], masks[Is]))... });
            }
        }

        // Only AVX-512 builds use PDEP and PEXT. AMD CPUs before Zen 3 run them
        // in slow microcode, and none of them has AVX-512.

        // bit_extract
        template <class A, class T, class = detail::enable_bmi2_t<T>>
        XSIMD_INLINE batch<T, A> bit_extract(batch<T, A> const& x, batch<T, A> const& m, requires_arch<bmi2<avx512f>>) noexcept
        {
            auto op = [](auto v, auto k) noexcept
            {
                if constexpr (sizeof(v) == 4)
                    return _pext_u32(v, k);
                else
                    return _pext_u64(v, k);
            };
            return detail::bmi2_apply(x, m, op, std::make_index_sequence<batch<T, A>::size> {});
        }

        // bit_deposit
        template <class A, class T, class = detail::enable_bmi2_t<T>>
        XSIMD_INLINE batch<T, A> bit_deposit(batch<T, A> const& x, batch<T, A> const& m, requires_arch<bmi2<avx512f>>) noexcept
        {
            auto op = [](auto v, auto k) noexcept
            {
                if constexpr (sizeof(v) == 4)
                    return _pdep_u32(v, k);
                else
                    return _pdep_u64(v, k);
            };
            return detail::bmi2_apply(x, m, op, std::make_index_sequence<batch<T, A>::size> {});
        }
    }
}

#endif
