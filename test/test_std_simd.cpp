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

// test_std_simd_first.cpp compiles this file with the std headers before xsimd.
#ifndef XSIMD_TEST_STD_SIMD_FIRST
#include "xsimd/xsimd.hpp"
#endif

#if __has_include(<simd>)
#include <simd>
#endif
#if __has_include(<experimental/simd>)
#include <experimental/simd>
#endif

#include "xsimd/xsimd.hpp"

#if (defined(__glibcxx_simd) || defined(__cpp_lib_simd) || defined(__cpp_lib_experimental_parallel_simd)) && !defined(XSIMD_NO_SUPPORTED_ARCHITECTURE)

#include "test_utils.hpp"

#include <array>
#include <cstddef>
#include <type_traits>
#include <vector>

#if defined(__glibcxx_simd) || defined(__cpp_lib_simd)
struct std_simd
{
    template <class T, std::size_t N>
    using vec = std::simd::vec<T, N>;
    template <class T, std::size_t N>
    using mask = std::simd::mask<T, N>;
};
#endif

#ifdef __cpp_lib_experimental_parallel_simd
struct experimental_simd
{
    template <class T, std::size_t N>
    using vec = std::experimental::simd<T, std::experimental::simd_abi::deduce_t<T, N>>;
    template <class T, std::size_t N>
    using mask = std::experimental::simd_mask<T, std::experimental::simd_abi::deduce_t<T, N>>;
};

struct experimental_fixed_size
{
    template <class T, std::size_t N>
    using vec = std::experimental::fixed_size_simd<T, N>;
    template <class T, std::size_t N>
    using mask = std::experimental::fixed_size_simd_mask<T, N>;
};
#endif

template <class Lib, class T, std::size_t N, class = void>
struct has_vec : std::false_type
{
};

template <class Lib, class T, std::size_t N>
struct has_vec<Lib, T, N, std::enable_if_t<std::is_default_constructible_v<typename Lib::template vec<T, N>>>> : std::true_type
{
};

// The members of a std vector, but a size() that is not static.
struct other_library_vec
{
    using value_type = float;
    using abi_type = int;
    using mask_type = bool;
    std::size_t size() const;
};
static_assert(!std::is_convertible_v<other_library_vec, xsimd::batch<float>> && !std::is_convertible_v<xsimd::batch<float>, other_library_vec>);

template <class Lib, class B>
void check_interop()
{
    using T = typename B::value_type;
    using M = typename B::batch_bool_type;
    constexpr std::size_t size = B::size;
    if constexpr (has_vec<Lib, T, size>::value)
    {
        using V = typename Lib::template vec<T, size>;
        using K = typename Lib::template mask<T, size>;
        using other = std::conditional_t<std::is_same_v<T, float>, int, float>;

        static_assert(std::is_convertible_v<B, V> && std::is_convertible_v<V, B>);
        static_assert(std::is_convertible_v<M, K> && std::is_convertible_v<K, M>);
        static_assert(!std::is_convertible_v<B, K> && !std::is_convertible_v<K, B>);
        static_assert(!std::is_convertible_v<V, M>);
        static_assert(!std::is_convertible_v<std::vector<T>, B> && !std::is_convertible_v<std::vector<bool>, M>);
        if constexpr (has_vec<Lib, T, size + 1>::value)
        {
            using wider = typename Lib::template vec<T, size + 1>;
            static_assert(!std::is_convertible_v<B, wider> && !std::is_convertible_v<wider, B>);
        }
        if constexpr (has_vec<Lib, other, size>::value)
        {
            using other_vec = typename Lib::template vec<other, size>;
            static_assert(!std::is_convertible_v<B, other_vec> && !std::is_convertible_v<other_vec, B>);
        }

        std::array<T, size> in;
        for (std::size_t i = 0; i < size; ++i)
        {
            in[i] = T(37 * i + 200); // sets the sign bit of some bytes
        }
        V const v = B::load_unaligned(in.data());
        B const b = v;
        for (std::size_t i = 0; i < size; ++i)
        {
            CHECK_EQ(T(v[i]), in[i]);
            CHECK_EQ(b.get(i), in[i]);
        }

        // Each lane alone, then no lane, then all lanes.
        for (std::size_t j = 0; j < size + 2; ++j)
        {
            std::array<bool, size> lanes;
            for (std::size_t i = 0; i < size; ++i)
            {
                lanes[i] = i == j || j == size + 1;
            }
            K const k = M::load_unaligned(lanes.data());
            M const m = k;
            for (std::size_t i = 0; i < size; ++i)
            {
                CHECK_EQ(bool(k[i]), lanes[i]);
                CHECK_EQ(m.get(i), lanes[i]);
            }
        }
    }
}

template <class B>
void check_all_libraries()
{
#if defined(__glibcxx_simd) || defined(__cpp_lib_simd)
    check_interop<std_simd, B>();
#endif
#ifdef __cpp_lib_experimental_parallel_simd
    check_interop<experimental_simd, B>();
    check_interop<experimental_fixed_size, B>();
#endif
}

TEST_CASE_TEMPLATE("[std_simd interop]", B, BATCH_TYPES)
{
    check_all_libraries<B>();
}

#if XSIMD_WITH_EMULATED
#if defined(__glibcxx_simd) || defined(__cpp_lib_simd)
static_assert(has_vec<std_simd, float, 10>::value && has_vec<std_simd, signed char, 128>::value);
#endif
#ifdef __cpp_lib_experimental_parallel_simd
static_assert(has_vec<experimental_simd, float, 10>::value && has_vec<experimental_fixed_size, float, 10>::value);
#endif

TEST_CASE("[std_simd emulated interop]")
{
    check_all_libraries<xsimd::batch<float, xsimd::emulated<320>>>();
    check_all_libraries<xsimd::batch<signed char, xsimd::emulated<1024>>>();
}
#endif

#endif
