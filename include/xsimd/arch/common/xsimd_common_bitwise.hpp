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

#ifndef XSIMD_COMMON_BITWISE_HPP
#define XSIMD_COMMON_BITWISE_HPP

#include "./xsimd_common_bit.hpp"
#include "./xsimd_common_details.hpp"

#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#if XSIMD_TARGET_X86 && defined(__BMI2__)
#include <immintrin.h>

namespace xsimd
{
    namespace kernel
    {
        namespace detail
        {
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

        template <class A, class T, class = detail::enable_bmi2_t<T>>
        XSIMD_INLINE batch<T, A> bit_extract(batch<T, A> const& x, batch<T, A> const& m, requires_arch<A>) noexcept
        {
            return detail::bmi2_extract(x, m, std::make_index_sequence<batch<T, A>::size> {});
        }

        template <class A, class T, class = detail::enable_bmi2_t<T>>
        XSIMD_INLINE batch<T, A> bit_deposit(batch<T, A> const& x, batch<T, A> const& m, requires_arch<A>) noexcept
        {
            return detail::bmi2_deposit(x, m, std::make_index_sequence<batch<T, A>::size> {});
        }
    }
}
#endif

namespace xsimd
{

    namespace kernel
    {

        using namespace types;

        namespace detail
        {
            template <class F, std::size_t... Is>
            XSIMD_INLINE void static_for(F&& f, std::index_sequence<Is...>) noexcept
            {
                (f(std::integral_constant<std::size_t, Is> {}), ...);
            }

            constexpr std::size_t ilog2(std::size_t n) noexcept
            {
                std::size_t r = 0;
                while (n > 1)
                {
                    n >>= 1;
                    ++r;
                }
                return r;
            }

            // Parallel suffix from compress4 in Hacker's Delight, 2nd ed., section 7-4.
            // https://github.com/hcs0/Hackers-Delight/blob/master/compress.c.txt#L89-L93
            // Bit i is the parity of bits 0 through i, independently in each lane.
            template <class B>
            XSIMD_INLINE B parallel_suffix(B const& mk) noexcept
            {
                B mp = mk;
                constexpr std::size_t steps = ilog2(sizeof(typename B::value_type) * CHAR_BIT);
                static_for([&](auto I)
                           {
                               constexpr std::size_t i = decltype(I)::value;
                               mp = mp ^ (mp << (1 << i)); },
                           std::make_index_sequence<steps> {});
                return mp;
            }

            // Find the selected positions that move right in this round, then update m and mk.
            template <int Shift, class B>
            XSIMD_INLINE B bit_compaction_mask(B& m, B& mk) noexcept
            {
                const B mp = parallel_suffix(mk);
                const B mv = mp & m;
                m = (m ^ mv) | (mv >> Shift);
                mk = mk & ~mp;
                return mv;
            }
        }

        // Hacker's Delight, 2nd ed., Figure 7-10. The scalar compress example uses
        // the same working mask m, gap markers mk, move mask mv and selected bits t.
        // https://github.com/hcs0/Hackers-Delight/blob/master/compress.c.txt#L80
        template <class A, class T, class>
        XSIMD_INLINE batch<T, A> bit_extract(batch<T, A> const& input_x, batch<T, A> const& input_m, requires_arch<common>) noexcept
        {
            using U = as_unsigned_integer_t<T>;
            using B = batch<U, A>;

            constexpr std::size_t steps = detail::ilog2(sizeof(U) * CHAR_BIT);

            B m = bitwise_cast<U>(input_m);
            B x = bitwise_cast<U>(input_x) & m;
            B mk = (~m) << 1;
            detail::static_for([&](auto I)
                               {
                                   constexpr std::size_t i = decltype(I)::value;
                                   constexpr int shift = 1 << i;
                                   const B mv = detail::bit_compaction_mask<shift>(m, mk);
                                   const B t = x & mv;
                                   x = (x ^ t) | (t >> shift); },
                               std::make_index_sequence<steps> {});
            return bitwise_cast<T>(x);
        }

        // Hacker's Delight, 2nd ed., Figure 7-12. The scalar expand example saves
        // the move masks in an array and applies them in reverse order.
        // https://github.com/hcs0/Hackers-Delight/blob/master/expand.c.txt#L55
        template <class A, class T, class>
        XSIMD_INLINE batch<T, A> bit_deposit(batch<T, A> const& input_x, batch<T, A> const& input_m, requires_arch<common>) noexcept
        {
            using U = as_unsigned_integer_t<T>;
            using B = batch<U, A>;

            constexpr std::size_t steps = detail::ilog2(sizeof(U) * CHAR_BIT);

            const B m0 = bitwise_cast<U>(input_m);
            B m = m0;
            B mk = (~m) << 1;
            std::array<B, steps> move_masks;
            detail::static_for([&](auto I)
                               {
                                   constexpr std::size_t i = decltype(I)::value;
                                   move_masks[i] = detail::bit_compaction_mask<(1 << i)>(m, mk); },
                               std::make_index_sequence<steps> {});

            B x = bitwise_cast<U>(input_x);
            detail::static_for([&](auto I)
                               {
                                   constexpr std::size_t i = detail::ilog2(sizeof(U) * CHAR_BIT) - 1 - decltype(I)::value;
                                   const B mv = move_masks[i];
                                   const B t = x << (1 << i);
                                   x = (x & ~mv) | (t & mv); },
                               std::make_index_sequence<steps> {});
            return bitwise_cast<T>(x & m0);
        }

        // popcount
        // SWAR fold on 64-bit lanes, the efficient implementation from
        // https://en.wikipedia.org/wiki/Hamming_weight#Efficient_implementation
        template <class A, class T, class>
        XSIMD_INLINE batch<T, A> popcount(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            using w_type = batch<uint64_t, A>;
            constexpr std::size_t bits = sizeof(T) * CHAR_BIT;

            // Every step runs on 64-bit lanes whatever T is. Each step confines
            // its own carries, so a bit that crosses a T boundary is always
            // masked off again, and targets with no narrow shift do not pay for
            // one to be emulated.
            w_type x = bitwise_cast<uint64_t>(self);
            constexpr uint64_t m1 = xsimd::detail::byte_fill<uint64_t>(0x55);
            constexpr uint64_t m2 = xsimd::detail::byte_fill<uint64_t>(0x33);
            constexpr uint64_t m4 = xsimd::detail::byte_fill<uint64_t>(0x0f);
            x = x - ((x >> 1) & w_type(m1));
            x = (x & w_type(m2)) + ((x >> 2) & w_type(m2));
            x = (x + (x >> 4)) & w_type(m4);
            if constexpr (bits == 8)
                return bitwise_cast<T>(x);

            // Byte counts are at most 8, so a per-lane sum is at most 64 and no
            // byte carries into the next. The final mask keeps the one byte per
            // lane that holds the whole count and drops the bytes that summed
            // across a lane boundary.
            x = x + (x >> 8);
            if constexpr (bits >= 32)
                x = x + (x >> 16);
            if constexpr (bits >= 64)
                x = x + (x >> 32);
            return bitwise_cast<T>(x) & batch<T, A>(T(0xff));
        }
    }
}

#endif
