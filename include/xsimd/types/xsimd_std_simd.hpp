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

#ifndef XSIMD_STD_SIMD_HPP
#define XSIMD_STD_SIMD_HPP

#include "../config/xsimd_macros.hpp"
#include "./xsimd_batch_fwd.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

// Conversions to and from std::simd and std::experimental::simd. A std type is known by its
// members and never by its name, so xsimd includes no std SIMD header and any include order works.
namespace xsimd
{
    namespace detail
    {
        template <class S, class T, std::size_t N, class = void>
        struct is_std_simd : std::false_type
        {
        };

        template <class S, class T, std::size_t N>
        struct is_std_simd<S, T, N, std::void_t<typename S::abi_type, typename S::mask_type, std::enable_if_t<std::is_same_v<typename S::value_type, T> && std::size_t(S::size()) == N>>>
            : std::true_type
        {
        };

        // std::experimental::simd offers a conversion from the array of an emulated batch, but
        // libstdc++ does not compile it.
        template <class Reg>
        struct is_array_register : std::false_type
        {
        };

        template <class T, std::size_t N>
        struct is_array_register<std::array<T, N>> : std::true_type
        {
        };

        template <class S, class Reg>
        struct has_std_register
            : std::bool_constant<!is_array_register<typename Reg::register_type>::value && std::is_constructible_v<S, typename Reg::register_type> && std::is_constructible_v<typename Reg::register_type, S>>
        {
        };

        // The vector that holds the lanes of a std mask, with -1 in each set lane.
        template <class S, class = void>
        struct std_mask_vector
        {
        };

        // std::experimental::simd_mask. The one of libc++ has no where() yet and gets no conversion.
        template <class S>
        struct std_mask_vector<S, std::void_t<typename S::abi_type, decltype(where(std::declval<S const&>(), std::declval<typename S::simd_type&>()))>>
        {
            using type = typename S::simd_type;
            static constexpr bool has_bits = false;
            template <class T>
            static constexpr bool holds = std::is_same_v<T, typename type::value_type>;

            static XSIMD_INLINE type get(S const& m) noexcept
            {
                type v(0);
                where(m, v) = typename type::value_type(-1);
                return v;
            }
        };

        // std::simd::basic_mask. Clang takes a second std::void_t for a redefinition.
        template <class S>
        struct std_mask_vector<S, std::enable_if_t<!std::is_void_v<typename S::abi_type> && sizeof(-std::declval<S const&>())>>
        {
            using type = decltype(-std::declval<S const&>());
            static constexpr bool has_bits = true;
            template <class T>
            static constexpr bool holds = sizeof(T) == sizeof(typename type::value_type);

            static XSIMD_INLINE type get(S const& m) noexcept { return -m; }
        };

        template <class S, class M, class = void>
        struct is_std_simd_mask : std::false_type
        {
        };

        // M::size is read last: it does not compile if T does not divide the width.
        template <class S, class T, class A>
        struct is_std_simd_mask<S, batch_bool<T, A>, std::enable_if_t<std::is_same_v<typename S::value_type, bool> && std_mask_vector<S>::template holds<T>>>
            : std::bool_constant<std::size_t(S::size()) == batch_bool<T, A>::size>
        {
        };

        // Both masks hold one bit for each lane, as with AVX-512.
        template <class S, class Reg>
        struct both_masks_are_bits
            : std::bool_constant<std_mask_vector<S>::has_bits && std::is_integral_v<typename Reg::register_type>>
        {
        };

        template <class S, class T, class A>
        XSIMD_INLINE batch_bool<T, A> std_mask_to_batch(S const& m) noexcept
        {
            if constexpr (both_masks_are_bits<S, batch_bool<T, A>>::value)
            {
                return typename batch_bool<T, A>::register_type(m.to_ullong());
            }
            else
            {
                using U = typename std_mask_vector<S>::type::value_type;
                return batch_bool_cast<T>(batch<U, A>(std_mask_vector<S>::get(m)) == batch<U, A>(U(-1)));
            }
        }

        template <class S, class T, class A>
        XSIMD_INLINE S std_mask_from_batch(batch_bool<T, A> const& b) noexcept
        {
            if constexpr (both_masks_are_bits<S, batch_bool<T, A>>::value)
            {
                return S(b.to_native());
            }
            else if constexpr (!std_mask_vector<S>::has_bits && sizeof(S) <= sizeof(std::uint64_t))
            {
                // A TS mask made of bits: libstdc++ with clang rejects the compare below for it.
                std::uint64_t const bits = b.mask();
                S m(false);
                for (std::size_t i = 0; i < b.size; ++i)
                {
                    m[i] = ((bits >> i) & 1) != 0;
                }
                return m;
            }
            else
            {
                using V = typename std_mask_vector<S>::type;
                using U = typename V::value_type;
                return S(V(select(batch_bool_cast<U>(b), batch<U, A>(U(-1)), batch<U, A>(U(0)))) != V(U(0)));
            }
        }
    }
}

#endif
