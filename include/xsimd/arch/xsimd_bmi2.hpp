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

#include "../types/xsimd_bmi2_avx2_register.hpp"
#include "../types/xsimd_bmi2_avx512f_register.hpp"
#include "../types/xsimd_bmi2_sse2_register.hpp"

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

            template <class T, class A, std::size_t... Is>
            XSIMD_INLINE batch<T, A> bmi2_extract(batch<T, A> const& x, batch<T, A> const& m, std::index_sequence<Is...>) noexcept
            {
                using U = as_unsigned_integer_t<T>;
                using B = batch<U, A>;
                alignas(A::alignment()) std::array<U, B::size> values, masks;
                xsimd::bitwise_cast<U>(x).store_aligned(values.data());
                xsimd::bitwise_cast<U>(m).store_aligned(masks.data());

                if constexpr (sizeof(U) == 4)
                {
                    return xsimd::bitwise_cast<T>(B { _pext_u32(values[Is], masks[Is])... });
                }
                else
                {
                    return xsimd::bitwise_cast<T>(B { _pext_u64(values[Is], masks[Is])... });
                }
            }

            template <class T, class A, std::size_t... Is>
            XSIMD_INLINE batch<T, A> bmi2_deposit(batch<T, A> const& x, batch<T, A> const& m, std::index_sequence<Is...>) noexcept
            {
                using U = as_unsigned_integer_t<T>;
                using B = batch<U, A>;
                alignas(A::alignment()) std::array<U, B::size> values, masks;
                xsimd::bitwise_cast<U>(x).store_aligned(values.data());
                xsimd::bitwise_cast<U>(m).store_aligned(masks.data());

                if constexpr (sizeof(U) == 4)
                {
                    return xsimd::bitwise_cast<T>(B { _pdep_u32(values[Is], masks[Is])... });
                }
                else
                {
                    return xsimd::bitwise_cast<T>(B { _pdep_u64(values[Is], masks[Is])... });
                }
            }
        }

        // PDEP and PEXT are scalar, so one kernel serves every bmi2<Base> wrapper,
        // whatever its register width. The tag is spelled bmi2<Base> const& rather
        // than requires_arch<bmi2<Base>> so that Base can be deduced.

        // bit_extract
        template <class A, class T, class Base, class = detail::enable_bmi2_t<T>>
        XSIMD_INLINE batch<T, A> bit_extract(batch<T, A> const& x, batch<T, A> const& m, bmi2<Base> const&) noexcept
        {
            return detail::bmi2_extract(x, m, std::make_index_sequence<batch<T, A>::size> {});
        }

        // bit_deposit
        template <class A, class T, class Base, class = detail::enable_bmi2_t<T>>
        XSIMD_INLINE batch<T, A> bit_deposit(batch<T, A> const& x, batch<T, A> const& m, bmi2<Base> const&) noexcept
        {
            return detail::bmi2_deposit(x, m, std::make_index_sequence<batch<T, A>::size> {});
        }
    }
}

#endif
