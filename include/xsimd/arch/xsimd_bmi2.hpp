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

            // The bmi2 level that arch A is built on, or void if there is none.
            template <class A>
            using bmi2_base_t = std::conditional_t<std::is_base_of_v<bmi2<avx512f>, A>, avx512f,
                                                   std::conditional_t<std::is_base_of_v<bmi2<avx2>, A>, avx2,
                                                                      std::conditional_t<std::is_base_of_v<bmi2<sse2>, A>, sse2, void>>>;

            // Whether to run PDEP/PEXT, which AMD before Zen 3 runs in slow microcode.
            // fast_bmi2 is only false on AMD before Zen 3, which has no AVX-512,
            // so bmi2<avx512f> kernels don't read it.
            template <class Base>
            XSIMD_INLINE bool use_pdep_pext() noexcept
            {
#if defined(__znver1__) || defined(__znver2__)
                return false; // compiling for AMD Zen 1 or Zen 2
#else
                if constexpr (std::is_same_v<Base, avx512f>)
                    return true;
                else
                    return xsimd::detail::fast_bmi2;
#endif
            }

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
        // whatever its register width. Base is computed from A by bmi2_base_t,
        // because the compiler cannot deduce it through requires_arch<bmi2<Base>>.
        // Where PDEP and PEXT are slow, the kernels defer to the best kernel of Base.

        // bit_extract
        template <class A, class T, class Base = detail::bmi2_base_t<A>,
                  class = std::enable_if_t<!std::is_void_v<Base>>, class = detail::enable_bmi2_t<T>>
        XSIMD_INLINE batch<T, A> bit_extract(batch<T, A> const& x, batch<T, A> const& m, requires_arch<bmi2<Base>>) noexcept
        {
            if (!detail::use_pdep_pext<Base>())
                return bit_extract<A>(x, m, Base {});
            return detail::bmi2_extract(x, m, std::make_index_sequence<batch<T, A>::size> {});
        }

        // bit_deposit
        template <class A, class T, class Base = detail::bmi2_base_t<A>,
                  class = std::enable_if_t<!std::is_void_v<Base>>, class = detail::enable_bmi2_t<T>>
        XSIMD_INLINE batch<T, A> bit_deposit(batch<T, A> const& x, batch<T, A> const& m, requires_arch<bmi2<Base>>) noexcept
        {
            if (!detail::use_pdep_pext<Base>())
                return bit_deposit<A>(x, m, Base {});
            return detail::bmi2_deposit(x, m, std::make_index_sequence<batch<T, A>::size> {});
        }
    }
}

#endif
