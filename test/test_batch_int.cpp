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

#include "xsimd/xsimd.hpp"
#ifndef XSIMD_NO_SUPPORTED_ARCHITECTURE

#include "test_utils.hpp"

#include <climits>
#include <type_traits>

namespace xsimd
{
    static_assert(std::is_same_v<decltype(xsimd::popcount(batch<uint8_t> {})), batch<uint8_t>>, "popcount on uint8_t batch returns batch<uint8_t>");
    static_assert(std::is_same_v<decltype(xsimd::popcount(batch<uint16_t> {})), batch<uint16_t>>, "popcount on uint16_t batch returns batch<uint16_t>");
    static_assert(std::is_same_v<decltype(xsimd::popcount(batch<uint32_t> {})), batch<uint32_t>>, "popcount on uint32_t batch returns batch<uint32_t>");
    static_assert(std::is_same_v<decltype(xsimd::popcount(batch<uint64_t> {})), batch<uint64_t>>, "popcount on uint64_t batch returns batch<uint64_t>");

    template <class T, std::size_t N = T::size>
    struct test_int_min_max
    {
        bool run()
        {
            return true;
        }
    };

    template <class T>
    struct test_int_min_max<batch<T>, 2>
    {
        void run()
        {
            using B = batch<T>;
            using BB = batch_bool<T>;
            using A = std::array<T, 2>;

            T max = std::numeric_limits<T>::max();
            T min = std::numeric_limits<T>::min();
            std::array<T, 2> maxmin_cmp { { max, min } };
            B maxmin = { max, min };
            INFO("numeric max and min");
            CHECK_BATCH_EQ(maxmin, maxmin_cmp);

            B a = { 1, 3 };
            B b(2);
            B c = { 2, 3 };

            auto r1 = xsimd::max(a, c);
            auto r3 = xsimd::min(a, c);

            INFO("max");
            CHECK_BATCH_EQ(r1, (A { { 2, 3 } }));
            INFO("min");
            CHECK_BATCH_EQ(r3, (A { { 1, 3 } }));

            auto r4 = a < b; // test lt
            BB e4 = { 1, 0 };
            CHECK_UNARY(xsimd::all(r4 == e4));
        }
    };

    template <class T>
    struct test_int_min_max<batch<T>, 4>
    {
        void run()
        {
            using B = batch<T>;
            using BB = batch_bool<T>;
            using A = std::array<T, 4>;

            B a = { 1, 3, 1, 1 };
            B b(2);
            B c = { 2, 3, 2, 3 };

            auto r1 = xsimd::max(a, c);
            auto r3 = xsimd::min(a, c);

            INFO("max");
            CHECK_BATCH_EQ(r1, (A { { 2, 3, 2, 3 } }));
            INFO("min");
            CHECK_BATCH_EQ(r3, (A { { 1, 3, 1, 1 } }));

            auto r4 = a < b; // test lt
            BB e4 = { 1, 0, 1, 1 };
            CHECK_UNARY(xsimd::all(r4 == e4));
        }
    };

    template <class T>
    struct test_int_min_max<batch<T>, 8>
    {
        void run()
        {
            using B = batch<T>;
            using BB = batch_bool<T>;
            using A = std::array<T, 8>;

            T max = std::numeric_limits<T>::max();
            T min = std::numeric_limits<T>::min();
            std::array<T, 8> maxmin_cmp { { 0, 0, max, 0, min, 0, 0, 0 } };
            B maxmin = { 0, 0, max, 0, min, 0, 0, 0 };
            INFO("numeric max and min");
            CHECK_BATCH_EQ(maxmin, maxmin_cmp);

            B a { 1, 3, 1, 3, 1, 1, 3, 3 };
            B b { 2 };
            B c { 2, 3, 2, 3, 2, 3, 2, 3 };

            auto r1 = xsimd::max(a, c);
            auto r3 = xsimd::min(a, c);
            auto r4 = a < b; // test lt
            INFO("max");
            CHECK_BATCH_EQ(r1, (A { { 2, 3, 2, 3, 2, 3, 3, 3 } }));
            INFO("min");
            CHECK_BATCH_EQ(r3, (A { { 1, 3, 1, 3, 1, 1, 2, 3 } }));

            BB e4 = { 1, 0, 1, 0, 1, 1, 0, 0 };
            CHECK_UNARY(xsimd::all(r4 == e4));
        }
    };

    template <class T>
    struct test_int_min_max<batch<T>, 16>
    {
        void run()
        {
            using B = batch<T>;
            using BB = batch_bool<T>;
            using A = std::array<T, 16>;

            T max = std::numeric_limits<T>::max();
            T min = std::numeric_limits<T>::min();
            std::array<T, 16> maxmin_cmp { { 0, 0, max, 0, min, 0, 0, 0, 0, 0, max, 0, min, 0, 0, 0 } };
            B maxmin = { 0, 0, max, 0, min, 0, 0, 0, 0, 0, max, 0, min, 0, 0, 0 };
            INFO("numeric max and min");
            CHECK_BATCH_EQ(maxmin, maxmin_cmp);

            B a = { 1, 3, 1, 3, 1, 3, 1, 3, 3, 3, 3, 3, min, max, max, min };
            B b(2);
            B c = { 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3 };
            auto r1 = xsimd::max(a, b);
            auto r3 = xsimd::min(a, b);
            auto r4 = a < b; // test lt
            auto r5 = a == c;
            auto r6 = a != c;

            INFO("max");
            CHECK_BATCH_EQ(r1, (A { { 2, 3, 2, 3, 2, 3, 2, 3, 3, 3, 3, 3, 2, max, max, 2 } }));
            INFO("min");
            CHECK_BATCH_EQ(r3, (A { { 1, 2, 1, 2, 1, 2, 1, 2, 2, 2, 2, 2, min, 2, 2, min } }));

            BB e4 = { 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1 };
            CHECK_UNARY(xsimd::all(r4 == e4));

            BB e5 = { 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0 };
            CHECK_UNARY(xsimd::all(r5 == e5));
            CHECK_UNARY(xsimd::all(r6 == !e5));
        }
    };

    template <class T>
    struct test_int_min_max<batch<T>, 32>
    {
        void run()
        {
            using B = batch<T>;
            using BB = batch_bool<T>;
            using A = std::array<T, 32>;
            T max = std::numeric_limits<T>::max();
            T min = std::numeric_limits<T>::min();

            B a = { 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 3, 3, 3, 3, min, max, max, min };
            B b = 2;

            auto r1 = xsimd::max(a, b);
            auto r3 = xsimd::min(a, b);
            auto r4 = a < b; // test lt
            INFO("max");
            CHECK_BATCH_EQ(r1, (A { { 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 3, 3, 3, 3, 2, max, max, 2 } }));
            INFO("min");
            CHECK_BATCH_EQ(r3, (A { { 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 2, 2, 2, 2, min, 2, 2, min } }));

            BB e4 = { 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1 };
            CHECK_UNARY(xsimd::all(r4 == e4));
        }
    };
}

template <class B>
struct batch_int_test
{
    using batch_type = B;
    using value_type = typename B::value_type;
    static constexpr size_t size = B::size;
    using array_type = std::array<value_type, size>;
    using bool_array_type = std::array<bool, size>;

    array_type lhs;
    array_type rhs;
    array_type shift;

    batch_int_test()
    {
        using signed_value_type = std::make_signed_t<value_type>;
        for (size_t i = 0; i < size; ++i)
        {
            bool negative_lhs = std::is_signed_v<value_type> && (i % 2 == 1);
            lhs[i] = value_type(i) * (negative_lhs ? -10 : 10);
            if (lhs[i] == value_type(0))
            {
                lhs[i] += value_type(1);
            }
            rhs[i] = value_type(i) + value_type(4);
            shift[i] = signed_value_type(i) % (CHAR_BIT * sizeof(value_type));
        }
    }

    void test_modulo() const
    {
        // batch % batch
        {
            array_type expected;
            std::transform(lhs.cbegin(), lhs.cend(), rhs.cbegin(), expected.begin(),
                           [](const value_type& l, const value_type& r)
                           { return l % r; });
            batch_type res = batch_lhs() % batch_rhs();
            INFO("batch % batch");
            CHECK_BATCH_EQ(res, expected);
        }
    }

    void test_shift() const
    {
        int32_t nb_sh = 3;
        // batch << scalar
        {
            array_type expected;
            std::transform(lhs.cbegin(), lhs.cend(), expected.begin(),
                           [nb_sh](const value_type& v)
                           { return xsimd::abs(v) << nb_sh; });
            batch_type res = abs(batch_lhs()) << nb_sh;
            INFO("batch << scalar");
            CHECK_BATCH_EQ(res, expected);
        }
        // batch << batch
        {
            array_type expected;
            std::transform(lhs.cbegin(), lhs.cend(), shift.cbegin(), expected.begin(),
                           [](const value_type& l, const value_type& r)
                           { return xsimd::abs(l) << r; });
            batch_type res = abs(batch_lhs()) << batch_shift();
            INFO("batch << batch");
            CHECK_BATCH_EQ(res, expected);
        }
        // batch >> scalar
        {
            array_type expected;
            std::transform(lhs.cbegin(), lhs.cend(), expected.begin(),
                           [nb_sh](const value_type& v)
                           { return v >> nb_sh; });
            batch_type res = batch_lhs() >> nb_sh;
            INFO("batch >> scalar");
            CHECK_BATCH_EQ(res, expected);
        }
        // batch >> batch
        {
            array_type expected;
            std::transform(lhs.cbegin(), lhs.cend(), shift.cbegin(), expected.begin(),
                           [](const value_type& l, const value_type& r)
                           { return l >> r; });
            batch_type res = batch_lhs() >> batch_shift();
            INFO("batch >> batch");
            CHECK_BATCH_EQ(res, expected);
        }
    }

    void test_more_shift() const
    {
        int32_t s = static_cast<int32_t>(sizeof(value_type) * 8);
        batch_type lhs = batch_type(value_type(1));
        batch_type res;

        for (int32_t i = 0; i < s; ++i)
        {
            res = lhs << i;
            batch_type expected(value_type(1) << i);
            CHECK_BATCH_EQ(res, expected);
        }
        lhs = batch_type(std::numeric_limits<value_type>::max());
        for (int32_t i = 0; i < s; ++i)
        {
            res = lhs >> i;
            batch_type expected(std::numeric_limits<value_type>::max() >> i);
            CHECK_BATCH_EQ(res, expected);
        }
    }

    void test_min_max() const
    {
        xsimd::test_int_min_max<batch_type> t;
        t.run();
    }

    // 0, ~0, single bits, prefixes, suffixes and pseudo-random words
    static array_type bit_patterns(size_t seed)
    {
        constexpr size_t bits = sizeof(value_type) * CHAR_BIT;
        using U = std::make_unsigned_t<value_type>;
        array_type a;
        for (size_t i = 0; i < size; ++i)
        {
            size_t k = seed * size + i;
            size_t sh = k % bits;
            U u;
            switch (k % 6)
            {
            case 0:
                u = U(0);
                break;
            case 1:
                u = U(~U(0));
                break;
            case 2:
                u = U(U(1) << sh);
                break;
            case 3:
                u = U(~U(0)) << sh;
                break;
            case 4:
                u = U(U(U(1) << sh) - U(1));
                break;
            default:
                u = U(k * 0x9E3779B9u + 0x7F4A7C15u);
                break;
            }
            a[i] = value_type(u);
        }
        return a;
    }

    // independent oracle: one shift per bit, so the check cannot pass by
    // agreeing with the SWAR fold or the lookup tables it is testing
    static value_type naive_popcount(value_type v)
    {
        using U = std::make_unsigned_t<value_type>;
        int n = 0;
        for (U u(v); u; u = U(u >> 1))
            n += int(u & U(1));
        return value_type(n);
    }

    void test_popcount() const
    {
        for (size_t s = 0; s < 6; ++s)
        {
            array_type in = bit_patterns(s), expected;
            std::transform(in.cbegin(), in.cend(), expected.begin(), naive_popcount);
            INFO("popcount, pattern " << s);
            batch_type const in_batch = batch_type::load_unaligned(in.data());
            CHECK_BATCH_EQ(xsimd::popcount(in_batch), expected);
            // run the common SWAR kernel directly, so arch overrides cannot hide it
            INFO("popcount common kernel, pattern " << s);
            CHECK_BATCH_EQ((xsimd::kernel::popcount<typename B::arch_type>(in_batch, xsimd::kernel::requires_arch<xsimd::common> {})), expected);
        }

        // one isolated bit per bit position, lanes mixed with 0 and ~0
        constexpr size_t bits = sizeof(value_type) * CHAR_BIT;
        using U = std::make_unsigned_t<value_type>;
        for (size_t b = 0; b < bits; ++b)
        {
            for (size_t r = 0; r < 3; ++r)
            {
                array_type in, expected;
                U const lane[3] = { U(U(1) << b), U(0), U(~U(0)) };
                for (size_t i = 0; i < size; ++i)
                    in[i] = value_type(lane[(i + r) % 3]);
                std::transform(in.cbegin(), in.cend(), expected.begin(), naive_popcount);
                INFO("popcount, bit " << b << ", lane offset " << r);
                batch_type const in_batch = batch_type::load_unaligned(in.data());
                CHECK_BATCH_EQ(xsimd::popcount(in_batch), expected);
                INFO("popcount common kernel, bit " << b << ", lane offset " << r);
                CHECK_BATCH_EQ((xsimd::kernel::popcount<typename B::arch_type>(in_batch, xsimd::kernel::requires_arch<xsimd::common> {})), expected);
            }
        }

        // every lane holds the same value with bits - k bits set: a count
        // spilling across a lane boundary raises a neighbour above bits - k
        for (size_t k = 0; k < bits; ++k)
        {
            array_type in, expected;
            for (size_t i = 0; i < size; ++i)
                in[i] = value_type(U(U(~U(0)) >> k));
            std::transform(in.cbegin(), in.cend(), expected.begin(), naive_popcount);
            INFO("popcount, all lanes to " << bits - k << " bits");
            batch_type const in_batch = batch_type::load_unaligned(in.data());
            CHECK_BATCH_EQ(xsimd::popcount(in_batch), expected);
        }
    }

    void test_bit_deposit_extract() const
    {
        using U = std::make_unsigned_t<value_type>;
        auto scalar_deposit = [](value_type value, value_type mask)
        {
            constexpr size_t bits = sizeof(U) * CHAR_BIT;
            U result = 0;
            size_t packed = 0;
            for (size_t pos = 0; pos < bits; ++pos)
            {
                if ((U(mask) >> pos) & U(1))
                {
                    result = U(result | (((U(value) >> packed) & U(1)) << pos));
                    ++packed;
                }
            }
            return value_type(result);
        };

        auto scalar_extract = [](value_type value, value_type mask)
        {
            constexpr size_t bits = sizeof(U) * CHAR_BIT;
            U result = 0;
            size_t packed = 0;
            for (size_t pos = 0; pos < bits; ++pos)
            {
                if ((U(mask) >> pos) & U(1))
                {
                    result = U(result | (((U(value) >> pos) & U(1)) << packed));
                    ++packed;
                }
            }
            return value_type(result);
        };

        auto check = [&](array_type const& values, array_type const& masks)
        {
            const auto x = batch_type::load_unaligned(values.data());
            const auto mask = batch_type::load_unaligned(masks.data());
            array_type expected;

            std::transform(values.cbegin(), values.cend(), masks.cbegin(), expected.begin(), scalar_deposit);
            CHECK_BATCH_EQ(xsimd::bit_deposit(x, mask), expected);
            // run the common kernels directly, so arch overrides cannot hide them
            CHECK_BATCH_EQ((xsimd::kernel::bit_deposit<typename B::arch_type>(x, mask, xsimd::kernel::requires_arch<xsimd::common> {})), expected);

            std::transform(values.cbegin(), values.cend(), masks.cbegin(), expected.begin(), scalar_extract);
            const auto extracted = xsimd::bit_extract(x, mask);
            CHECK_BATCH_EQ(extracted, expected);
            CHECK_BATCH_EQ((xsimd::kernel::bit_extract<typename B::arch_type>(x, mask, xsimd::kernel::requires_arch<xsimd::common> {})), expected);
            CHECK_UNARY(xsimd::all(xsimd::bit_deposit(extracted, mask) == (x & mask)));
        };

        array_type full_mask;
        full_mask.fill(value_type(-1));
        for (size_t input = 0; input < 6; ++input)
        {
            INFO("bit_deposit/bit_extract, input pattern " << input);
            const auto values = bit_patterns(input);
            check(values, array_type {});
            check(values, full_mask);
            for (size_t mask = 0; mask < 6; ++mask)
            {
                INFO("mask pattern " << mask);
                check(values, bit_patterns(mask));
            }
        }
    }

    void test_less_than_underflow() const
    {
        batch_type test_negative_compare = batch_type(5) - 6;
        if (std::is_unsigned_v<value_type>)
        {
            CHECK_FALSE(xsimd::any(test_negative_compare < 1));
        }
        else
        {
            CHECK_UNARY(xsimd::all(test_negative_compare < 1));
        }
    }

private:
    batch_type batch_lhs() const
    {
        return batch_type::load_unaligned(lhs.data());
    }

    batch_type batch_rhs() const
    {
        return batch_type::load_unaligned(rhs.data());
    }

    batch_type batch_shift() const
    {
        return batch_type::load_unaligned(shift.data());
    }
};

TEST_CASE_TEMPLATE("[batch int tests]", B, BATCH_INT_TYPES)
{
    batch_int_test<B> Test;

    SUBCASE("modulo")
    {
        Test.test_modulo();
    }

    SUBCASE("shift")
    {
        Test.test_shift();
    }

    SUBCASE("more_shift")
    {
        Test.test_more_shift();
    }

    SUBCASE("min_max")
    {
        Test.test_min_max();
    }

    SUBCASE("less_than_underflow")
    {
        Test.test_less_than_underflow();
    }

    SUBCASE("bit_deposit_extract")
    {
        Test.test_bit_deposit_extract();
    }

    // popcount is defined on unsigned types only, much like std::popcount.
    if constexpr (std::is_unsigned_v<typename B::value_type>)
    {
        SUBCASE("popcount")
        {
            Test.test_popcount();
        }
    }
}
#endif
