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

#ifndef XSIMD_COMMON_MATH_HPP
#define XSIMD_COMMON_MATH_HPP

#include "../xsimd_scalar.hpp"
#include "./xsimd_common_details.hpp"
#include "./xsimd_common_trigo.hpp"

#include <type_traits>

namespace xsimd
{

    namespace kernel
    {

        using namespace types;
        // abs
        template <class A, class T, class>
        XSIMD_INLINE batch<T, A> abs(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            if (std::is_unsigned_v<T>)
                return self;
            else
            {
                auto sign = bitofsign(self);
                auto inv = self ^ sign;
                return inv - sign;
            }
        }

        template <class A, class T>
        XSIMD_INLINE batch<T, A> abs(batch<std::complex<T>, A> const& z, requires_arch<common>) noexcept
        {
            return hypot(z.real(), z.imag());
        }

        // avg
        template <class A, class T>
        XSIMD_INLINE batch<T, A> avg(batch<T, A> const& x, batch<T, A> const& y, requires_arch<common>) noexcept
        {
            if constexpr (std::is_integral_v<T>)
            {
                if constexpr (std::is_signed_v<T>)
                {
                    // Inspired by
                    // https://stackoverflow.com/questions/5697500/take-the-average-of-two-signed-numbers-in-c
                    auto t = (x & y) + ((x ^ y) >> 1);
                    auto t_u = bitwise_cast<std::make_unsigned_t<T>>(t);
                    return t + (bitwise_cast<T>(t_u >> (8 * sizeof(T) - 1)) & (x ^ y));
                }
                else
                {
                    return (x & y) + ((x ^ y) >> 1);
                }
            }
            else
            {
                return (x + y) / 2;
            }
        }

        // avgr
        template <class A, class T>
        XSIMD_INLINE batch<T, A> avgr(batch<T, A> const& x, batch<T, A> const& y, requires_arch<common>) noexcept
        {
            if constexpr (std::is_integral_v<T>)
            {
                constexpr unsigned shift = 8 * sizeof(T) - 1;
                auto adj = std::is_signed_v<T> ? ((x ^ y) & 0x1) : (((x ^ y) << shift) >> shift);
                return ::xsimd::kernel::avg(x, y, A {}) + adj;
            }
            else
            {
                return ::xsimd::kernel::avg(x, y, A {});
            }
        }

        // batch_cast
        template <class A, class T>
        XSIMD_INLINE batch<T, A> batch_cast(batch<T, A> const& self, batch<T, A> const&, requires_arch<common>) noexcept
        {
            return self;
        }

        namespace detail
        {
            template <class A, class T_out, class T_in>
            XSIMD_INLINE batch<T_out, A> batch_cast(batch<T_in, A> const& self, batch<T_out, A> const& out, requires_arch<common>, with_fast_conversion) noexcept
            {
                return fast_cast(self, out, A {});
            }
#if defined(__clang__) || __GNUC__
            template <class A, class T_out, class T_in>
            XSIMD_INLINE batch<T_out, A> batch_cast(batch<T_in, A> const& self, batch<T_out, A> const&, requires_arch<common>, with_slow_conversion) noexcept
                __attribute__((no_sanitize("undefined")));
#endif
            template <class A, class T_out, class T_in>
            XSIMD_INLINE batch<T_out, A> batch_cast(batch<T_in, A> const& self, batch<T_out, A> const&, requires_arch<common>, with_slow_conversion) noexcept
            {
                static_assert(!std::is_same_v<T_in, T_out>, "there should be no conversion for this type combination");
                using batch_type_in = batch<T_in, A>;
                using batch_type_out = batch<T_out, A>;
                static_assert(batch_type_in::size == batch_type_out::size, "compatible sizes");
                alignas(A::alignment()) T_in buffer_in[batch_type_in::size];
                alignas(A::alignment()) T_out buffer_out[batch_type_out::size];
                self.store_aligned(&buffer_in[0]);
                for (size_t i = 0; i < batch_type_in::size; ++i)
                    buffer_out[i] = static_cast<T_out>(buffer_in[i]);
                return batch_type_out::load_aligned(buffer_out);
            }

        }

        template <class A, class T_out, class T_in>
        XSIMD_INLINE batch<T_out, A> batch_cast(batch<T_in, A> const& self, batch<T_out, A> const& out, requires_arch<common>) noexcept
        {
            return detail::batch_cast(self, out, A {}, detail::conversion_type<A, T_in, T_out> {});
        }

        // bitofsign
        template <class A, class T>
        XSIMD_INLINE batch<T, A> bitofsign(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            static_assert(std::is_integral_v<T>, "int type implementation");
            if (std::is_unsigned_v<T>)
                return batch<T, A>(0);
            else
                return self >> (T)(8 * sizeof(T) - 1);
        }

        template <class A>
        XSIMD_INLINE batch<float, A> bitofsign(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            return self & constants::signmask<batch<float, A>>();
        }
        template <class A>
        XSIMD_INLINE batch<double, A> bitofsign(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            return self & constants::signmask<batch<double, A>>();
        }

        // bitwise_cast
        template <class A, class T>
        XSIMD_INLINE batch<T, A> bitwise_cast(batch<T, A> const& self, batch<T, A> const&, requires_arch<common>) noexcept
        {
            return self;
        }

        // cbrt
        /* origin: boost/simd/arch/common/simd/function/cbrt.hpp */
        /*
         * ====================================================
         * copyright 2016 NumScale SAS
         *
         * Distributed under the Boost Software License, Version 1.0.
         * (See copy at http://boost.org/LICENSE_1_0.txt)
         * ====================================================
         */
        template <class A>
        XSIMD_INLINE batch<float, A> cbrt(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<float, A>;
            batch_type z = abs(self);
#ifndef XSIMD_NO_DENORMALS
            auto denormal = z < constants::smallestposval<batch_type>();
            z = select(denormal, z * constants::twotonmb<batch_type>(), z);
            batch_type f = select(denormal, constants::twotonmbo3<batch_type>(), batch_type(1.));
#endif
            const batch_type CBRT2(bit_cast<float>(0x3fa14518));
            const batch_type CBRT4(bit_cast<float>(0x3fcb2ff5));
            const batch_type CBRT2I(bit_cast<float>(0x3f4b2ff5));
            const batch_type CBRT4I(bit_cast<float>(0x3f214518));
            using i_type = as_integer_t<batch_type>;
            i_type e;
            batch_type x = frexp(z, e);
            x = detail::horner<batch_type,
                               0x3ece0609,
                               0x3f91eb77,
                               0xbf745265,
                               0x3f0bf0fe,
                               0xbe09e49a>(x);
            auto flag = e >= i_type(0);
            i_type e1 = abs(e);
            i_type rem = e1;
            e1 /= i_type(3);
            rem -= e1 * i_type(3);
            e = e1 * sign(e);
            const batch_type cbrt2 = select(batch_bool_cast<float>(flag), CBRT2, CBRT2I);
            const batch_type cbrt4 = select(batch_bool_cast<float>(flag), CBRT4, CBRT4I);
            batch_type fact = select(batch_bool_cast<float>(rem == i_type(1)), cbrt2, batch_type(1.));
            fact = select(batch_bool_cast<float>(rem == i_type(2)), cbrt4, fact);
            x = ldexp(x * fact, e);
            x -= (x - z / (x * x)) * batch_type(1.f / 3.f);
#ifndef XSIMD_NO_DENORMALS
            x = (x | bitofsign(self)) * f;
#else
            x = x | bitofsign(self);
#endif
#ifndef XSIMD_NO_INFINITIES
            return select(self == batch_type(0.) || isinf(self), self, x);
#else
            return select(self == batch_type(0.), self, x);
#endif
        }

        template <class A>
        XSIMD_INLINE batch<double, A> cbrt(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<double, A>;
            batch_type z = abs(self);
#ifndef XSIMD_NO_DENORMALS
            auto denormal = z < constants::smallestposval<batch_type>();
            z = select(denormal, z * constants::twotonmb<batch_type>(), z);
            batch_type f = select(denormal, constants::twotonmbo3<batch_type>(), batch_type(1.));
#endif
            const batch_type CBRT2(bit_cast<double>(int64_t(0x3ff428a2f98d728b)));
            const batch_type CBRT4(bit_cast<double>(int64_t(0x3ff965fea53d6e3d)));
            const batch_type CBRT2I(bit_cast<double>(int64_t(0x3fe965fea53d6e3d)));
            const batch_type CBRT4I(bit_cast<double>(int64_t(0x3fe428a2f98d728b)));
            using i_type = as_integer_t<batch_type>;
            i_type e;
            batch_type x = frexp(z, e);
            x = detail::horner<batch_type,
                               0x3fd9c0c12122a4feull,
                               0x3ff23d6ee505873aull,
                               0xbfee8a4ca3ba37b8ull,
                               0x3fe17e1fc7e59d58ull,
                               0xbfc13c93386fdff6ull>(x);
            auto flag = e >= typename i_type::value_type(0);
            i_type e1 = abs(e);
            i_type rem = e1;
            e1 /= i_type(3);
            rem -= e1 * i_type(3);
            e = e1 * sign(e);
            const batch_type cbrt2 = select(batch_bool_cast<double>(flag), CBRT2, CBRT2I);
            const batch_type cbrt4 = select(batch_bool_cast<double>(flag), CBRT4, CBRT4I);
            batch_type fact = select(batch_bool_cast<double>(rem == i_type(1)), cbrt2, batch_type(1.));
            fact = select(batch_bool_cast<double>(rem == i_type(2)), cbrt4, fact);
            x = ldexp(x * fact, e);
            x -= (x - z / (x * x)) * batch_type(1. / 3.);
            x -= (x - z / (x * x)) * batch_type(1. / 3.);
#ifndef XSIMD_NO_DENORMALS
            x = (x | bitofsign(self)) * f;
#else
            x = x | bitofsign(self);
#endif
#ifndef XSIMD_NO_INFINITIES
            return select(self == batch_type(0.) || isinf(self), self, x);
#else
            return select(self == batch_type(0.), self, x);
#endif
        }

        // clip
        template <class A, class T>
        XSIMD_INLINE batch<T, A> clip(batch<T, A> const& self, batch<T, A> const& lo, batch<T, A> const& hi, requires_arch<common>) noexcept
        {
            return min(hi, max(self, lo));
        }

        // copysign
        template <class A, class T, class = std::enable_if_t<std::is_floating_point_v<T>>>
        XSIMD_INLINE batch<T, A> copysign(batch<T, A> const& self, batch<T, A> const& other, requires_arch<common>) noexcept
        {
            return abs(self) | bitofsign(other);
        }

        // erf

        namespace detail
        {
            /* origin: boost/simd/arch/common/detail/common/erf_kernel.hpp */
            /*
             * ====================================================
             * copyright 2016 NumScale SAS
             *
             * Distributed under the Boost Software License, Version 1.0.
             * (See copy at http://boost.org/LICENSE_1_0.txt)
             * ====================================================
             */
            template <class B>
            struct erf_kernel;

            template <class A>
            struct erf_kernel<batch<float, A>>
            {
                using batch_type = batch<float, A>;
                // computes erf(a0)/a0
                // x is sqr(a0) and 0 <= abs(a0) <= 2/3
                static XSIMD_INLINE batch_type erf1(const batch_type& x) noexcept
                {
                    return detail::horner<batch_type,
                                          0x3f906eba, //   1.128379154774254e+00
                                          0xbec0937e, //  -3.761252839094832e-01
                                          0x3de70f22, //   1.128218315189123e-01
                                          0xbcdb61f4, //  -2.678010670585737e-02
                                          0x3ba4468d, //   5.013293006147870e-03
                                          0xba1fc83b //  -6.095205117313012e-04
                                          >(x);
                }

                // computes erfc(x)*exp(sqr(x))
                // x >=  2/3
                static XSIMD_INLINE batch_type erfc2(const batch_type& x) noexcept
                {
                    return detail::horner<batch_type,
                                          0x3f0a0e8b, //   5.392844046572836e-01
                                          0xbf918a62, //  -1.137035586823118e+00
                                          0x3e243828, //   1.603704761054187e-01
                                          0x3ec4ca6e, //   3.843569094305250e-01
                                          0x3e1175c7, //   1.420508523645926e-01
                                          0x3e2006f0, //   1.562764709849380e-01
                                          0xbfaea865, //  -1.364514006347145e+00
                                          0x4050b063, //   3.260765682222576e+00
                                          0xc0cd1a85, //  -6.409487379234005e+00
                                          0x40d67e3b, //   6.702908785399893e+00
                                          0xc0283611 //  -2.628299919293280e+00
                                          >(x);
                }

                static XSIMD_INLINE batch_type erfc3(const batch_type& x) noexcept
                {
                    return (batch_type(1.) - x) * detail::horner<batch_type,
                                                                 0x3f7ffffe, //   9.9999988e-01
                                                                 0xbe036d7e, //  -1.2834737e-01
                                                                 0xbfa11698, //  -1.2585020e+00
                                                                 0xbffc9284, //  -1.9732213e+00
                                                                 0xc016c985, //  -2.3560498e+00
                                                                 0x3f2cff3b, //   6.7576951e-01
                                                                 0xc010d956, //  -2.2632651e+00
                                                                 0x401b5680, //   2.4271545e+00
                                                                 0x41aa8e55 //   2.1319498e+01
                                                                 >(x);
                }
            };

            template <class A>
            struct erf_kernel<batch<double, A>>
            {
                using batch_type = batch<double, A>;
                // computes erf(a0)/a0
                // x is sqr(a0) and 0 <= abs(a0) <= 0.65
                static XSIMD_INLINE batch_type erf1(const batch_type& x) noexcept
                {
                    return detail::horner<batch_type,
                                          0x3ff20dd750429b61ull, // 1.12837916709551
                                          0x3fc16500f106c0a5ull, // 0.135894887627278
                                          0x3fa4a59a4f02579cull, // 4.03259488531795E-02
                                          0x3f53b7664358865aull, // 1.20339380863079E-03
                                          0x3f110512d5b20332ull // 6.49254556481904E-05
                                          >(x)
                        / detail::horner<batch_type,
                                         0x3ff0000000000000ull, // 1
                                         0x3fdd0a84eb1ca867ull, // 0.453767041780003
                                         0x3fb64536ca92ea2full, // 8.69936222615386E-02
                                         0x3f8166f75999dbd1ull, // 8.49717371168693E-03
                                         0x3f37ea4332348252ull // 3.64915280629351E-04
                                         >(x);
                }

                // computes erfc(x)*exp(x*x)
                // 0.65 <= abs(x) <= 2.2
                static XSIMD_INLINE batch_type erfc2(const batch_type& x) noexcept
                {
                    return detail::horner<batch_type,
                                          0x3feffffffbbb552bull, // 0.999999992049799
                                          0x3ff54dfe9b258a60ull, // 1.33154163936765
                                          0x3fec1986509e687bull, // 0.878115804155882
                                          0x3fd53dd7a67c7e9full, // 0.331899559578213
                                          0x3fb2488a6b5cb5e5ull, // 7.14193832506776E-02
                                          0x3f7cf4cfe0aacbb4ull, // 7.06940843763253E-03
                                          0x0ull // 0
                                          >(x)
                        / detail::horner<batch_type,
                                         0x3ff0000000000000ull, // 1
                                         0x4003adeae79b9708ull, // 2.45992070144246
                                         0x40053b1052dca8bdull, // 2.65383972869776
                                         0x3ff9e677c2777c3cull, // 1.61876655543871
                                         0x3fe307622fcff772ull, // 0.594651311286482
                                         0x3fc033c113a7deeeull, // 0.126579413030178
                                         0x3f89a996639b0d00ull // 1.25304936549413E-02
                                         >(x);
                }

                // computes erfc(x)*exp(x*x)
                // 2.2 <= abs(x) <= 6
                static XSIMD_INLINE batch_type erfc3(const batch_type& x) noexcept
                {
                    return detail::horner<batch_type,
                                          0x3fefff5a9e697ae2ull, // 0.99992114009714
                                          0x3ff9fa202deb88e5ull, // 1.62356584489367
                                          0x3ff44744306832aeull, // 1.26739901455873
                                          0x3fe29be1cff90d94ull, // 0.581528574177741
                                          0x3fc42210f88b9d43ull, // 0.157289620742839
                                          0x3f971d0907ea7a92ull, // 2.25716982919218E-02
                                          0x0ll // 0
                                          >(x)
                        / detail::horner<batch_type,
                                         0x3ff0000000000000ull, // 1
                                         0x400602f24bf3fdb6ull, // 2.75143870676376
                                         0x400afd487397568full, // 3.37367334657285
                                         0x400315ffdfd5ce91ull, // 2.38574194785344
                                         0x3ff0cfd4cb6cde9full, // 1.05074004614827
                                         0x3fd1d7ab774bb837ull, // 0.278788439273629
                                         0x3fa47bd61bbb3843ull // 4.00072964526861E-02
                                         >(x);
                }

                // computes erfc(rx)*exp(rx*rx)
                // x >=  6 rx = 1/x
                static XSIMD_INLINE batch_type erfc4(const batch_type& x) noexcept
                {
                    return detail::horner<batch_type,
                                          0xbc7e4ad1ec7d0000ll, // -2.627435221016534e-17
                                          0x3fe20dd750429a16ll, // 5.641895835477182e-01
                                          0x3db60000e984b501ll, // 2.000889609806154e-11
                                          0xbfd20dd753ae5dfdll, // -2.820947949598745e-01
                                          0x3e907e71e046a820ll, // 2.457786367990903e-07
                                          0x3fdb1494cac06d39ll, // 4.231311779019112e-01
                                          0x3f34a451701654f1ll, // 3.149699042180451e-04
                                          0xbff105e6b8ef1a63ll, // -1.063940737150596e+00
                                          0x3fb505a857e9ccc8ll, // 8.211757799454056e-02
                                          0x40074fbabc514212ll, // 2.913930388669777e+00
                                          0x4015ac7631f7ac4fll, // 5.418419628850713e+00
                                          0xc0457e03041e9d8bll, // -4.298446704382794e+01
                                          0x4055803d26c4ec4fll, // 8.600373238783617e+01
                                          0xc0505fce04ec4ec5ll // -6.549694941594051e+01
                                          >(x);
                }
            };
        }
        /* origin: boost/simd/arch/common/simd/function/erf.hpp */
        /*
         * ====================================================
         * copyright 2016 NumScale SAS
         *
         * Distributed under the Boost Software License, Version 1.0.
         * (See copy at http://boost.org/LICENSE_1_0.txt)
         * ====================================================
         */

        template <class A>
        XSIMD_INLINE batch<float, A> erf(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<float, A>;
            batch_type x = abs(self);
            batch_type r1(0.);
            auto test1 = x < batch_type(2.f / 3.f);
            if (any(test1))
            {
                r1 = self * detail::erf_kernel<batch_type>::erf1(x * x);
                if (all(test1))
                    return r1;
            }
            batch_type z = x / (batch_type(1.) + x);
            z -= batch_type(0.4f);
            batch_type r2 = batch_type(1.) - exp(-x * x) * detail::erf_kernel<batch_type>::erfc2(z);
            r2 = select(self < batch_type(0.), -r2, r2);
            r1 = select(test1, r1, r2);
#ifndef XSIMD_NO_INFINITIES
            r1 = select(xsimd::isinf(self), sign(self), r1);
#endif
            return r1;
        }

        template <class A>
        XSIMD_INLINE batch<double, A> erf(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<double, A>;
            batch_type x = abs(self);
            batch_type xx = x * x;
            batch_type lim1(0.65);
            batch_type lim2(2.2);
            auto test1 = x < lim1;
            batch_type r1(0.);
            if (any(test1))
            {
                r1 = self * detail::erf_kernel<batch_type>::erf1(xx);
                if (all(test1))
                    return r1;
            }
            auto test2 = x < lim2;
            auto test3 = test2 && !test1;
            batch_type ex = exp(-xx);
            if (any(test3))
            {
                batch_type z = batch_type(1.) - ex * detail::erf_kernel<batch_type>::erfc2(x);
                batch_type r2 = select(self < batch_type(0.), -z, z);
                r1 = select(test1, r1, r2);
                if (all(test1 || test3))
                    return r1;
            }
            batch_type z = batch_type(1.) - ex * detail::erf_kernel<batch_type>::erfc3(x);
            z = select(self < batch_type(0.), -z, z);
#ifndef XSIMD_NO_INFINITIES
            z = select(xsimd::isinf(self), sign(self), z);
#endif
            return select(test2, r1, z);
        }

        // erfc
        template <class A>
        XSIMD_INLINE batch<float, A> erfc(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<float, A>;
            batch_type x = abs(self);
            auto test0 = self < batch_type(0.);
            batch_type r1(0.);
            auto test1 = 3.f * x < 2.f;
            batch_type z = x / (batch_type(1.) + x);
            if (any(test1))
            {
                r1 = detail::erf_kernel<batch_type>::erfc3(z);
                if (all(test1))
                    return select(test0, batch_type(2.) - r1, r1);
            }

            z -= batch_type(0.4f);
            batch_type r2 = exp(-x * x) * detail::erf_kernel<batch_type>::erfc2(z);
            r1 = select(test1, r1, r2);
#ifndef XSIMD_NO_INFINITIES
            r1 = select(x == constants::infinity<batch_type>(), batch_type(0.), r1);
#endif
            return select(test0, batch_type(2.) - r1, r1);
        }

        template <class A>
        XSIMD_INLINE batch<double, A> erfc(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<double, A>;
            batch_type x = abs(self);
            batch_type xx = x * x;
            batch_type lim1(0.65);
            batch_type lim2(2.2);
            auto test0 = self < batch_type(0.);
            auto test1 = x < lim1;
            batch_type r1(0.);
            if (any(test1))
            {
                r1 = batch_type(1.) - x * detail::erf_kernel<batch_type>::erf1(xx);
                if (all(test1))
                    return select(test0, batch_type(2.) - r1, r1);
            }
            auto test2 = x < lim2;
            auto test3 = test2 && !test1;
            batch_type ex = exp(-xx);
            if (any(test3))
            {
                batch_type z = ex * detail::erf_kernel<batch_type>::erfc2(x);
                r1 = select(test1, r1, z);
                if (all(test1 || test3))
                    return select(test0, batch_type(2.) - r1, r1);
            }
            batch_type z = ex * detail::erf_kernel<batch_type>::erfc3(x);
            r1 = select(test2, r1, z);
#ifndef XSIMD_NO_INFINITIES
            r1 = select(x == constants::infinity<batch_type>(), batch_type(0.), r1);
#endif
            return select(test0, batch_type(2.) - r1, r1);
        }

        // estrin
        namespace detail
        {

            template <class B>
            struct estrin
            {
                B x;

                template <typename... Ts>
                XSIMD_INLINE B operator()(const Ts&... coefs) noexcept
                {
                    return eval(coefs...);
                }

            private:
                XSIMD_INLINE B eval(const B& c0) noexcept
                {
                    return c0;
                }

                XSIMD_INLINE B eval(const B& c0, const B& c1) noexcept
                {
                    return fma(x, c1, c0);
                }

                template <size_t... Is, class Tuple>
                XSIMD_INLINE B eval(std::index_sequence<Is...>, const Tuple& tuple)
                {
                    return estrin { x * x }(std::get<Is>(tuple)...);
                }

                template <class... Args>
                XSIMD_INLINE B eval(const std::tuple<Args...>& tuple) noexcept
                {
                    return eval(std::make_index_sequence<sizeof...(Args)>(), tuple);
                }

                template <class... Args>
                XSIMD_INLINE B eval(const std::tuple<Args...>& tuple, const B& c0) noexcept
                {
                    return eval(std::tuple_cat(tuple, std::make_tuple(eval(c0))));
                }

                template <class... Args>
                XSIMD_INLINE B eval(const std::tuple<Args...>& tuple, const B& c0, const B& c1) noexcept
                {
                    return eval(std::tuple_cat(tuple, std::make_tuple(eval(c0, c1))));
                }

                template <class... Args, class... Ts>
                XSIMD_INLINE B eval(const std::tuple<Args...>& tuple, const B& c0, const B& c1, const Ts&... coefs) noexcept
                {
                    return eval(std::tuple_cat(tuple, std::make_tuple(eval(c0, c1))), coefs...);
                }

                template <class... Ts>
                XSIMD_INLINE B eval(const B& c0, const B& c1, const Ts&... coefs) noexcept
                {
                    return eval(std::make_tuple(eval(c0, c1)), coefs...);
                }
            };
        }

        template <class T, class A, uint64_t... Coefs>
        XSIMD_INLINE batch<T, A> estrin(const batch<T, A>& self) noexcept
        {
            using batch_type = batch<T, A>;
            return detail::estrin<batch_type> { self }(detail::coef<batch_type, Coefs>()...);
        }

        // exp
        /* origin: boost/simd/arch/common/detail/simd/expo_base.hpp */
        /*
         * ====================================================
         * copyright 2016 NumScale SAS
         *
         * Distributed under the Boost Software License, Version 1.0.
         * (See copy at http://boost.org/LICENSE_1_0.txt)
         * ====================================================
         */
        namespace detail
        {
            enum exp_reduction_tag
            {
                exp_tag,
                exp2_tag,
                exp10_tag
            };

            template <class B, exp_reduction_tag Tag>
            struct exp_reduction_base;

            template <class B>
            struct exp_reduction_base<B, exp_tag>
            {
                static constexpr B maxlog() noexcept
                {
                    return constants::maxlog<B>();
                }

                static constexpr B minlog() noexcept
                {
                    return constants::minlog<B>();
                }
            };

            template <class B>
            struct exp_reduction_base<B, exp10_tag>
            {
                static constexpr B maxlog() noexcept
                {
                    return constants::maxlog10<B>();
                }

                static constexpr B minlog() noexcept
                {
                    return constants::minlog10<B>();
                }
            };

            template <class B>
            struct exp_reduction_base<B, exp2_tag>
            {
                static constexpr B maxlog() noexcept
                {
                    return constants::maxlog2<B>();
                }

                static constexpr B minlog() noexcept
                {
                    return constants::minlog2<B>();
                }
            };

            template <class T, class A, exp_reduction_tag Tag>
            struct exp_reduction;

            template <class A>
            struct exp_reduction<float, A, exp_tag> : exp_reduction_base<batch<float, A>, exp_tag>
            {
                using batch_type = batch<float, A>;
                static XSIMD_INLINE batch_type approx(const batch_type& x) noexcept
                {
                    batch_type y = detail::horner<batch_type,
                                                  0x3f000000, //  5.0000000e-01
                                                  0x3e2aa9a5, //  1.6666277e-01
                                                  0x3d2aa957, //  4.1665401e-02
                                                  0x3c098d8b, //  8.3955629e-03
                                                  0x3ab778cf //  1.3997796e-03
                                                  >(x);
                    return ++fma(y, x * x, x);
                }

                static XSIMD_INLINE batch_type reduce(const batch_type& a, batch_type& x) noexcept
                {
                    batch_type k = nearbyint(constants::invlog_2<batch_type>() * a);
                    detail::reassociation_barrier(k, "compensated exp range reduction");
                    x = fnma(k, constants::log_2hi<batch_type>(), a);
                    detail::reassociation_barrier(x, "compensated exp range reduction");
                    x = fnma(k, constants::log_2lo<batch_type>(), x);
                    return k;
                }
            };

            template <class A>
            struct exp_reduction<float, A, exp10_tag> : exp_reduction_base<batch<float, A>, exp10_tag>
            {
                using batch_type = batch<float, A>;
                static XSIMD_INLINE batch_type approx(const batch_type& x) noexcept
                {
                    return ++(detail::horner<batch_type,
                                             0x40135d8e, //    2.3025851e+00
                                             0x4029a926, //    2.6509490e+00
                                             0x400237da, //    2.0346589e+00
                                             0x3f95eb4c, //    1.1712432e+00
                                             0x3f0aacef, //    5.4170126e-01
                                             0x3e54dff1 //    2.0788552e-01
                                             >(x)
                              * x);
                }

                static XSIMD_INLINE batch_type reduce(const batch_type& a, batch_type& x) noexcept
                {
                    batch_type k = nearbyint(constants::invlog10_2<batch_type>() * a);
                    detail::reassociation_barrier(k, "compensated exp10 range reduction");
                    x = fnma(k, constants::log10_2hi<batch_type>(), a);
                    detail::reassociation_barrier(x, "compensated exp10 range reduction");
                    x -= k * constants::log10_2lo<batch_type>();
                    return k;
                }
            };

            template <class A>
            struct exp_reduction<float, A, exp2_tag> : exp_reduction_base<batch<float, A>, exp2_tag>
            {
                using batch_type = batch<float, A>;
                static XSIMD_INLINE batch_type approx(const batch_type& x) noexcept
                {
                    batch_type y = detail::horner<batch_type,
                                                  0x3e75fdf1, //    2.4022652e-01
                                                  0x3d6356eb, //    5.5502813e-02
                                                  0x3c1d9422, //    9.6178371e-03
                                                  0x3ab01218, //    1.3433127e-03
                                                  0x3922c8c4 //    1.5524315e-04
                                                  >(x);
                    return ++fma(y, x * x, x * constants::log_2<batch_type>());
                }

                static XSIMD_INLINE batch_type reduce(const batch_type& a, batch_type& x) noexcept
                {
                    batch_type k = nearbyint(a);
                    detail::reassociation_barrier(k, "compensated exp2 range reduction");
                    x = (a - k);
                    return k;
                }
            };

            template <class A>
            struct exp_reduction<double, A, exp_tag> : exp_reduction_base<batch<double, A>, exp_tag>
            {
                using batch_type = batch<double, A>;
                static XSIMD_INLINE batch_type approx(const batch_type& x) noexcept
                {
                    batch_type t = x * x;
                    return fnma(t,
                                detail::horner<batch_type,
                                               0x3fc555555555553eull,
                                               0xbf66c16c16bebd93ull,
                                               0x3f11566aaf25de2cull,
                                               0xbebbbd41c5d26bf1ull,
                                               0x3e66376972bea4d0ull>(t),
                                x);
                }

                static XSIMD_INLINE batch_type reduce(const batch_type& a, batch_type& hi, batch_type& lo, batch_type& x) noexcept
                {
                    batch_type k = nearbyint(constants::invlog_2<batch_type>() * a);
                    detail::reassociation_barrier(k, "compensated exp range reduction");
                    hi = fnma(k, constants::log_2hi<batch_type>(), a);
                    detail::reassociation_barrier(hi, "compensated exp range reduction");
                    lo = k * constants::log_2lo<batch_type>();
                    x = hi - lo;
                    return k;
                }

                static XSIMD_INLINE batch_type finalize(const batch_type& x, const batch_type& c, const batch_type& hi, const batch_type& lo) noexcept
                {
                    return batch_type(1.) - (((lo - (x * c) / (batch_type(2.) - c)) - hi));
                }
            };

            template <class A>
            struct exp_reduction<double, A, exp10_tag> : exp_reduction_base<batch<double, A>, exp10_tag>
            {
                using batch_type = batch<double, A>;
                static XSIMD_INLINE batch_type approx(const batch_type& x) noexcept
                {
                    batch_type xx = x * x;
                    batch_type px = x * detail::horner<batch_type, 0x40a2b4798e134a01ull, 0x40796b7a050349e4ull, 0x40277d9474c55934ull, 0x3fa4fd75f3062dd4ull>(xx);
                    batch_type x2 = px / (detail::horner1<batch_type, 0x40a03f37650df6e2ull, 0x4093e05eefd67782ull, 0x405545fdce51ca08ull>(xx) - px);
                    return ++(x2 + x2);
                }

                static XSIMD_INLINE batch_type reduce(const batch_type& a, batch_type&, batch_type&, batch_type& x) noexcept
                {
                    batch_type k = nearbyint(constants::invlog10_2<batch_type>() * a);
                    detail::reassociation_barrier(k, "compensated exp10 range reduction");
                    x = fnma(k, constants::log10_2hi<batch_type>(), a);
                    detail::reassociation_barrier(x, "compensated exp10 range reduction");
                    x = fnma(k, constants::log10_2lo<batch_type>(), x);
                    return k;
                }

                static XSIMD_INLINE batch_type finalize(const batch_type&, const batch_type& c, const batch_type&, const batch_type&) noexcept
                {
                    return c;
                }
            };

            template <class A>
            struct exp_reduction<double, A, exp2_tag> : exp_reduction_base<batch<double, A>, exp2_tag>
            {
                using batch_type = batch<double, A>;
                static XSIMD_INLINE batch_type approx(const batch_type& x) noexcept
                {
                    batch_type t = x * x;
                    return fnma(t,
                                detail::horner<batch_type,
                                               0x3fc555555555553eull,
                                               0xbf66c16c16bebd93ull,
                                               0x3f11566aaf25de2cull,
                                               0xbebbbd41c5d26bf1ull,
                                               0x3e66376972bea4d0ull>(t),
                                x);
                }

                static XSIMD_INLINE batch_type reduce(const batch_type& a, batch_type&, batch_type&, batch_type& x) noexcept
                {
                    batch_type k = nearbyint(a);
                    x = (a - k) * constants::log_2<batch_type>();
                    detail::reassociation_barrier(x, "keep reduced exponent ordered before finalize");
                    return k;
                }

                static XSIMD_INLINE batch_type finalize(const batch_type& x, const batch_type& c, const batch_type&, const batch_type&) noexcept
                {
                    return batch_type(1.) + x + x * c / (batch_type(2.) - c);
                }
            };

            template <exp_reduction_tag Tag, class A>
            XSIMD_INLINE batch<float, A> exp(batch<float, A> const& self) noexcept
            {
                using batch_type = batch<float, A>;
                using reducer_t = exp_reduction<float, A, Tag>;
                batch_type x;
                batch_type k = reducer_t::reduce(self, x);
                x = reducer_t::approx(x);
                x = select(self <= reducer_t::minlog(), batch_type(0.), ldexp(x, to_int(k)));
#ifndef __FAST_MATH__
                x = select(self >= reducer_t::maxlog(), constants::infinity<batch_type>(), x);
#endif
                return x;
            }

            template <exp_reduction_tag Tag, class A>
            XSIMD_INLINE batch<double, A> exp(batch<double, A> const& self) noexcept
            {
                using batch_type = batch<double, A>;
                using reducer_t = exp_reduction<double, A, Tag>;
                batch_type hi, lo, x;
                batch_type k = reducer_t::reduce(self, hi, lo, x);
                batch_type c = reducer_t::approx(x);
                c = reducer_t::finalize(x, c, hi, lo);
                c = select(self <= reducer_t::minlog(), batch_type(0.), ldexp(c, to_int(k)));
#ifndef __FAST_MATH__
                c = select(self >= reducer_t::maxlog(), constants::infinity<batch_type>(), c);
#endif
                return c;
            }
        }

        template <class A, class T>
        XSIMD_INLINE batch<T, A> exp(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            return detail::exp<detail::exp_tag>(self);
        }

        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> exp(batch<std::complex<T>, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<std::complex<T>, A>;
            auto isincos = sincos(self.imag());
            return exp(self.real()) * batch_type(std::get<1>(isincos), std::get<0>(isincos));
        }

        // exp10
        template <class A, class T>
        XSIMD_INLINE batch<T, A> exp10(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            batch_type out = detail::exp<detail::exp10_tag>(self);
            detail::reassociation_barrier(out, "prevent folding exp10 for literal inputs");
            return out;
        }

        // exp2
        template <class A, class T>
        XSIMD_INLINE batch<T, A> exp2(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            return detail::exp<detail::exp2_tag>(self);
        }

        // expm1
        namespace detail
        {
            /* origin: boost/simd/arch/common/detail/common/expm1_kernel.hpp */
            /*
             * ====================================================
             * copyright 2016 NumScale SAS
             *
             * Distributed under the Boost Software License, Version 1.0.
             * (See copy at http://boost.org/LICENSE_1_0.txt)
             * ====================================================
             */
            template <class A>
            static XSIMD_INLINE batch<float, A> expm1(const batch<float, A>& a) noexcept
            {
                using batch_type = batch<float, A>;
                batch_type k = nearbyint(constants::invlog_2<batch_type>() * a);
                batch_type x = fnma(k, constants::log_2hi<batch_type>(), a);
                x = fnma(k, constants::log_2lo<batch_type>(), x);
                batch_type hx = x * batch_type(0.5);
                batch_type hxs = x * hx;
                batch_type r = detail::horner<batch_type,
                                              0X3F800000UL, // 1
                                              0XBD08887FUL, // -3.3333298E-02
                                              0X3ACF6DB4UL // 1.582554
                                              >(hxs);
                batch_type t = fnma(r, hx, batch_type(3.));
                batch_type e = hxs * ((r - t) / (batch_type(6.) - x * t));
                e = fms(x, e, hxs);
                using i_type = as_integer_t<batch_type>;
                i_type ik = to_int(k);
                batch_type two2mk = ::xsimd::bitwise_cast<float>((constants::maxexponent<batch_type>() - ik) << constants::nmb<batch_type>());
                batch_type y = batch_type(1.) - two2mk - (e - x);
                return ldexp(y, ik);
            }

            template <class A>
            static XSIMD_INLINE batch<double, A> expm1(const batch<double, A>& a) noexcept
            {
                using batch_type = batch<double, A>;
                batch_type k = nearbyint(constants::invlog_2<batch_type>() * a);
                batch_type hi = fnma(k, constants::log_2hi<batch_type>(), a);
                batch_type lo = k * constants::log_2lo<batch_type>();
                batch_type x = hi - lo;
                batch_type hxs = x * x * batch_type(0.5);
                batch_type r = detail::horner<batch_type,
                                              0X3FF0000000000000ULL,
                                              0XBFA11111111110F4ULL,
                                              0X3F5A01A019FE5585ULL,
                                              0XBF14CE199EAADBB7ULL,
                                              0X3ED0CFCA86E65239ULL,
                                              0XBE8AFDB76E09C32DULL>(hxs);
                batch_type t = batch_type(3.) - r * batch_type(0.5) * x;
                batch_type e = hxs * ((r - t) / (batch_type(6) - x * t));
                batch_type c = (hi - x) - lo;
                e = (x * (e - c) - c) - hxs;
                using i_type = as_integer_t<batch_type>;
                i_type ik = to_int(k);
                batch_type two2mk = ::xsimd::bitwise_cast<double>((constants::maxexponent<batch_type>() - ik) << constants::nmb<batch_type>());
                batch_type ct1 = batch_type(1.) - two2mk - (e - x);
                batch_type ct2 = ++(x - (e + two2mk));
                batch_type y = select(k < batch_type(20.), ct1, ct2);
                return ldexp(y, ik);
            }

        }

        template <class A, class T>
        XSIMD_INLINE batch<T, A> expm1(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            auto x = detail::expm1(self);
#ifndef __FAST_MATH__
            x = select(self > constants::maxlog<batch_type>(), constants::infinity<batch_type>(), x);
#endif
            return select(self < constants::logeps<batch_type>(), batch_type(-1.), x);
        }

        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> expm1(const batch<std::complex<T>, A>& z, requires_arch<common>) noexcept
        {
            using batch_type = batch<std::complex<T>, A>;
            using real_batch = typename batch_type::real_batch;
            real_batch isin = sin(z.imag());
            real_batch rem1 = expm1(z.real());
            real_batch re = rem1 + 1.;
            real_batch si = sin(z.imag() * 0.5);
            return { rem1 - 2. * re * si * si, re * isin };
        }

        // polar
        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> polar(const batch<T, A>& r, const batch<T, A>& theta, requires_arch<common>) noexcept
        {
            auto sincosTheta = sincos(theta);
            return { r * sincosTheta.second, r * sincosTheta.first };
        }

        // fdim
        template <class A, class T>
        XSIMD_INLINE batch<T, A> fdim(batch<T, A> const& self, batch<T, A> const& other, requires_arch<common>) noexcept
        {
            return fmax(batch<T, A>(0), self - other);
        }

        // fmod
        template <class A, class T>
        XSIMD_INLINE batch<T, A> fmod(batch<T, A> const& self, batch<T, A> const& other, requires_arch<common>) noexcept
        {
            return fnma(trunc(self / other), other, self);
        }

        // frexp
        /* origin: boost/simd/arch/common/simd/function/ifrexp.hpp */
        /*
         * ====================================================
         * copyright 2016 NumScale SAS
         *
         * Distributed under the Boost Software License, Version 1.0.
         * (See copy at http://boost.org/LICENSE_1_0.txt)
         * ====================================================
         */
        template <class A, class T>
        XSIMD_INLINE batch<T, A> frexp(const batch<T, A>& self, batch<as_integer_t<T>, A>& exp, requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            using int_type = as_integer_t<T>;
            using i_type = batch<int_type, A>;
            i_type m1f = constants::mask1frexp<batch_type>();
            i_type r1 = m1f & ::xsimd::bitwise_cast<int_type>(self);
            batch_type x = self & ::xsimd::bitwise_cast<T>(~m1f);
            exp = (r1 >> constants::nmb<batch_type>()) - constants::maxexponentm1<batch_type>();
            exp = select(batch_bool_cast<typename i_type::value_type>(self != batch_type(0.)), exp, i_type(typename i_type::value_type(0)));
            return select((self != batch_type(0.)), x | ::xsimd::bitwise_cast<T>(constants::mask2frexp<batch_type>()), batch_type(0.));
        }

        // from bool
        template <class A, class T>
        XSIMD_INLINE batch<T, A> from_bool(batch_bool<T, A> const& self, requires_arch<common>) noexcept
        {
            return batch<T, A>((typename batch<T, A>::register_type)self.data) & batch<T, A>(1);
        }

        // horner
        template <class T, class A, uint64_t... Coefs>
        XSIMD_INLINE batch<T, A> horner(const batch<T, A>& self) noexcept
        {
            return detail::horner<batch<T, A>, Coefs...>(self);
        }

        // hypot
        template <class A, class T>
        XSIMD_INLINE batch<T, A> hypot(batch<T, A> const& self, batch<T, A> const& other, requires_arch<common>) noexcept
        {
            return sqrt(fma(self, self, other * other));
        }

        // ipow
        template <class A, class T, class ITy>
        XSIMD_INLINE batch<T, A> ipow(batch<T, A> const& self, ITy other, requires_arch<common>) noexcept
        {
            return ::xsimd::detail::ipow(self, other);
        }

        // ldexp
        /* origin: boost/simd/arch/common/simd/function/ldexp.hpp */
        /*
         * ====================================================
         * copyright 2016 NumScale SAS
         *
         * Distributed under the Boost Software License, Version 1.0.
         * (See copy at http://boost.org/LICENSE_1_0.txt)
         * ====================================================
         */
        template <class A, class T>
        XSIMD_INLINE batch<T, A> ldexp(const batch<T, A>& self, const batch<as_integer_t<T>, A>& other, requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            using itype = as_integer_t<batch_type>;
            itype ik = other + constants::maxexponent<T>();
            ik = ik << constants::nmb<T>();
            return self * ::xsimd::bitwise_cast<T>(ik);
        }

        // lgamma
        template <class A, class T>
        XSIMD_INLINE batch<T, A> lgamma(batch<T, A> const& self, requires_arch<common>) noexcept;

        namespace detail
        {
            // Algorithms and coefficients from FreeBSD msun e_lgamma_r.c and
            // e_lgammaf_r.c:
            // Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
            // Permission to use, copy, modify, and distribute this software is
            // freely granted, provided that this notice is preserved.
            // lgamma has two zeros between consecutive negative integers below -2,
            // where the reflection formula cancels. Around each of them up to -18
            // lgamma(z + t) = -log1p(t / p) + t * Q(t), p being the signed distance
            // of z to its nearest pole and Q a fitted polynomial.
            struct lgamma_zero
            {
                double hi, lo, pole, begin, end;
                int first, size;
            };

            XSIMD_INLINE double lgamma_near_zero(double x, double fallback) noexcept
            {
                static constexpr lgamma_zero zeros[] = {
                    { -0x1.5fb410a1bd901p+1, 0x1.a19a96d2e6f85p-54, 0x1.025f7af2137fap-2, -0x1.82c6b35a1de94p-3, 0x1.1e1b90ad97fc4p-3, 0, 17 },
                    { -0x1.3a7fc9600f86cp+1, -0x1.55f64f98af8d0p-55, -0x1.d3fe4b007c361p-2, -0x1.4110a84f19e31p-3, 0x1.319a6babd88a9p-2, 17, 22 },
                    { -0x1.fa471547c2fe5p+1, -0x1.70d4561291237p-56, 0x1.6e3aae0f406bdp-5, -0x1.e4b77d5fce2dep-6, 0x1.a6462f57d6fa0p-4, 39, 11 },
                    { -0x1.9260dbc9e59afp+1, -0x1.f717cd335a7b3p-53, -0x1.260dbc9e59af8p-3, -0x1.b7b0a66a7af14p-3, 0x1.6853403eb88fap-4, 50, 15 },
                    { -0x1.3f7577a6eeafdp+2, 0x1.5de5eab7f12cfp-53, 0x1.1510b222a0657p-7, -0x1.67333faebe43bp-8, 0x1.fa4e483901130p-7, 65, 6 },
                    { -0x1.0284e78599581p+2, 0x1.e78c1e9e43cfep-53, -0x1.4273c2ccac062p-5, -0x1.f2c0442bd8a75p-5, 0x1.9745f364ad179p-6, 71, 9 },
                    { -0x1.7fe92f591f40dp+2, -0x1.7dd4ed62cbd32p-52, 0x1.6d0a6e0bf2a09p-10, -0x1.d72e90eea1270p-11, 0x1.42316a3a57151p-9, 80, 4 },
                    { -0x1.4086a57f0b6d9p+2, -0x1.95262b72ca9cap-55, -0x1.0d4afe16db219p-7, -0x1.c749a0d3e1188p-7, 0x1.597d1e2dc0d64p-8, 84, 6 },
                    { -0x1.bffcbf76b86f0p+2, 0x1.853b29347b806p-57, 0x1.a044a3c880185p-13, -0x1.0c6f0c840b0c3p-13, 0x1.6d2ee387dc539p-12, 90, 4 },
                    { -0x1.8016b25897c8dp+2, 0x1.27e0f49a4ba72p-54, -0x1.6b25897c8ced8p-10, -0x1.3c05144754d75p-9, 0x1.d3d740a0994acp-11, 94, 4 },
                    { -0x1.ffff97f8159cfp+2, -0x1.e54f415a91586p-55, 0x1.a01fa98c3c356p-16, -0x1.0c4e6efc84fe6p-16, 0x1.6cb631fabc61cp-15, 98, 2 },
                    { -0x1.c0033fdedfe1fp+2, 0x1.20bb7d2324678p-52, -0x1.9fef6ff0f5be9p-13, -0x1.6c19431080ea2p-12, 0x1.0c23e762a2314p-13, 100, 4 },
                    { -0x1.1ffffa3884bd0p+3, -0x1.ff90c9d2ae925p-53, 0x1.71ded0bf801bdp-19, -0x1.dcf5622637c49p-20, 0x1.4421b402cd3d0p-18, 104, 2 },
                    { -0x1.000034028b3f9p+3, -0x1.f60cb3cec1cedp-52, -0x1.a01459fc9f60dp-16, -0x1.6c91570761a7ep-15, 0x1.0c44753923132p-16, 106, 2 },
                    { -0x1.3fffff6c0d7c0p+3, 0x1.197cea8c42d7dp-51, 0x1.27e50808cbe75p-22, -0x1.7d905d3b7f7bbp-23, 0x1.034cca75a888ap-21, 108, 2 },
                    { -0x1.200005c7768fbp+3, -0x1.b5b610ffb70d4p-54, -0x1.71dda3ec36b6cp-19, -0x1.441ddfcbcaa8fp-18, 0x1.dcf34f84c67cfp-20, 110, 2 },
                    { -0x1.5ffffff28cdd4p+3, 0x1.c9924a65aa486p-53, 0x1.ae64583932495p-26, -0x1.15803534a2b6cp-26, 0x1.7929aabaa4745p-25, 112, 2 },
                    { -0x1.40000093f2777p+3, -0x1.927b45d95e154p-52, -0x1.27e4eee649ed1p-22, -0x1.034c788f56af8p-21, 0x1.7d9030e59113fp-23, 114, 2 },
                    { -0x1.7ffffffee1127p+3, -0x1.ce1f7906b30f5p-54, 0x1.1eed8f18f0438p-29, -0x1.7200451603befp-30, 0x1.f6e2321e92aa7p-29, 116, 2 },
                    { -0x1.6000000d7322ap+3, -0x1.8aecb2d37ff52p-51, -0x1.ae6454c576597p-26, -0x1.79299f7b11111p-25, 0x1.15803229381dep-26, 118, 2 },
                    { -0x1.9fffffffe9edcp+3, 0x1.84f40342d001cp-51, 0x1.6124613d00d0bp-33, -0x1.c762cafc0b4b1p-34, 0x1.357780f027b2cp-32, 120, 2 },
                    { -0x1.800000011eed9p+3, 0x1.19d5307e1fb5ep-53, -0x1.1eed8ee62acf8p-29, -0x1.f6e230d3b4614p-29, 0x1.720044bc75548p-30, 122, 2 },
                    { -0x1.bffffffffe6c7p+3, 0x1.d2a30f3dae0fbp-51, 0x1.93974a8c3cf6cp-37, -0x1.043873fb6d2abp-37, 0x1.61ad259c33f6dp-36, 124, 2 },
                    { -0x1.a000000016124p+3, -0x1.84e03341ee8ddp-51, -0x1.612461380cd08p-33, -0x1.357780e004055p-32, 0x1.c762caf34ea56p-34, 126, 2 },
                    { -0x1.dfffffffffe52p+3, 0x1.fcf9ccfd8867ep-51, 0x1.ae7f3e733f622p-41, -0x1.15918cc7bd4dfp-41, 0x1.7941392e7a2bep-40, 128, 2 },
                    { -0x1.c000000001939p+3, -0x1.d2a2f4a73af63p-51, -0x1.93974a8bd29cfp-37, -0x1.61ad259ad96ddp-36, 0x1.043873fb0f5ebp-37, 130, 2 },
                    { -0x1.fffffffffffe5p+3, -0x1.80c18cc43ea26p-53, 0x1.ae7f3e733bc16p-45, -0x1.15918cc7ba1adp-45, 0x1.7941392e6e59bp-44, 132, 2 },
                    { -0x1.e0000000001aep+3, -0x1.fcf9ccde87210p-51, -0x1.ae7f3e7337a1dp-41, -0x1.7941392e60ea2p-40, 0x1.15918cc7b677dp-41, 134, 2 },
                    { -0x1.0ffffffffffffp+4, -0x1.ab4e23f3d49f1p-51, 0x1.952c77030ad84p-49, -0x1.053db1aceb331p-49, 0x1.631035d158161p-48, 136, 2 },
                    { -0x1.000000000000dp+4, -0x1.cfe7ce6768509p-50, -0x1.ae7f3e733b428p-45, -0x1.7941392e6cbc6p-44, 0x1.15918cc7b9aafp-45, 138, 2 },
                    { -0x1.2000000000000p+4, 0x1.6827863b97d9ap-53, 0x1.6827863b97d9ap-53, -0x1.d06dada530557p-54, 0x1.3b9ca19da3980p-52, 140, 2 },
                    { -0x1.1000000000001p+4, 0x1.ab4e23f3d4bbcp-51, -0x1.952c77030ad11p-49, -0x1.631035d157febp-48, 0x1.053db1aceb2ccp-49, 142, 2 },
                };
                static constexpr double coefficients[] = {
                    0x1.75fdccbb67a17p+2,
                    0x1.c5d009ae9b558p+2,
                    0x1.5d4a9de6202a6p+2,
                    0x1.0bf37a0d5fddap+2,
                    0x1.adeef4c2361fep+1,
                    0x1.5e2b7aa1a3b30p+1,
                    0x1.1c1d7cb6fd68fp+1,
                    0x1.d7b0f1cd50fe6p+0,
                    0x1.81f235f213a31p+0,
                    0x1.4d5e9a42f299fp+0,
                    0x1.1108e0bf2464bp+0,
                    0x1.0140cf7eaee36p+0,
                    0x1.99c2aa49b548cp-1,
                    0x1.e47cea59ac0bap-1,
                    0x1.4fc33cdbd630fp-1,
                    0x1.b8b1cf1e8c750p+0,
                    0x1.0642c569a2171p+1,
                    0x1.317f219681482p+12,
                    -0x1.4523fec5acd4cp+13,
                    0x1.3f0e0294b4028p+13,
                    -0x1.9876728faa275p+12,
                    0x1.b3bf43c768772p+11,
                    -0x1.d7b53494ca242p+10,
                    0x1.0f1df8f1cb932p+10,
                    -0x1.3cacb474a7abcp+9,
                    0x1.712e47f59d4b4p+8,
                    -0x1.af8aeb83ce544p+7,
                    0x1.fb976d5e8a9e2p+6,
                    -0x1.2ca97cd278f5ep+6,
                    0x1.6730c6899609fp+5,
                    -0x1.b158126a758e9p+4,
                    0x1.08e29e863c0bcp+4,
                    -0x1.486ee4da31d4fp+3,
                    0x1.a23eb46734a00p+2,
                    -0x1.0ebd1392fcdebp+2,
                    0x1.7ee7407672ff5p+1,
                    -0x1.0a50d12c23010p+1,
                    0x1.3b74ee31a1fdap+1,
                    -0x1.584ced9e411dfp-1,
                    0x1.7d13b6646da74p-3,
                    0x1.a9909564584dap-3,
                    0x1.808191777d0c5p-4,
                    0x1.13cdb293414f6p-2,
                    0x1.78983574b23dep-4,
                    0x1.69cadec2aa451p-2,
                    0x1.79435ee2de1b4p-4,
                    0x1.19d85f4883d37p-1,
                    0x1.6ce6691c018afp-4,
                    0x1.8a28880247c31p+0,
                    0x1.a4b8bccdefc90p+0,
                    -0x1.21f5d60d6942bp+1,
                    -0x1.398b4035cef17p-4,
                    -0x1.5b3e494321cc1p-1,
                    0x1.1ba3a55efa5abp-1,
                    -0x1.e83bad0c740c0p-2,
                    0x1.fda79756b556cp-2,
                    -0x1.a9658ffda93c7p-2,
                    0x1.e74cc09ea432ap-2,
                    -0x1.7900291da6240p-2,
                    0x1.01ab944e154afp-1,
                    -0x1.595d7239c8ba7p-2,
                    0x1.4def50ffd9dbap-1,
                    -0x1.605a21c3381a9p-2,
                    0x1.93e4c0d086dbap+0,
                    0x1.a26407f7f13cep-1,
                    0x1.5c757b024bfbfp-2,
                    0x1.190bb3b606467p-6,
                    0x1.1501eb7c83e26p-1,
                    0x1.a44270a56beb9p-7,
                    0x1.8deaecb1b4657p+0,
                    0x1.bb7ead068cb7cp+0,
                    -0x1.e43fc377edec8p-4,
                    0x1.0dba1f4e12c6fp-2,
                    -0x1.49cdfc2c0cb4fp-4,
                    0x1.667e5aebb5b54p-2,
                    -0x1.4c0a10adb67abp-4,
                    0x1.18afa0763a1a3p-1,
                    -0x1.7f6f92c48b866p-4,
                    0x1.8a4ef90ed8854p+0,
                    0x1.629a20aa6854dp+0,
                    0x1.14eea24b3fdc6p-1,
                    -0x1.dc9fde122d07dp-11,
                    0x1.91725e8ba0068p+0,
                    0x1.e08d03b56ed47p+0,
                    0x1.5c4e836d5f40dp-2,
                    -0x1.12e6b0a668084p-6,
                    0x1.14ffdcfeeafcep-1,
                    -0x1.7ccbf33379acap-6,
                    0x1.8dfbffa392fe4p+0,
                    0x1.ae39c1fb52be5p+0,
                    0x1.14f986a1ae95dp-1,
                    -0x1.4a5b3508539f3p-9,
                    0x1.940fa897d8212p+0,
                    0x1.021512691609cp+1,
                    0x1.14eea3867eb2ap-1,
                    -0x1.c56db818c5631p-8,
                    0x1.917481c278bc5p+0,
                    0x1.de520e595d9bdp+0,
                    0x1.960fc00e635e0p+0,
                    0x1.12031e45f87b9p+1,
                    0x1.14f98812e138cp-1,
                    -0x1.bae799c521e44p-9,
                    0x1.940fe3821eaf5p+0,
                    0x1.01ec063d8b323p+1,
                    0x1.97a44ea1aa0c2p+0,
                    0x1.2039b767311a0p+1,
                    0x1.960fc7ea46313p+0,
                    0x1.11fdf6403ae22p+1,
                    0x1.98ebfd0824430p+0,
                    0x1.2d0641f7c0b84p+1,
                    0x1.97a44f54bec9fp+0,
                    0x1.20392429c44bep+1,
                    0x1.99facc65a9272p+0,
                    0x1.38a923fba91f7p+1,
                    0x1.98ebfd16cef46p+0,
                    0x1.2d06333293148p+1,
                    0x1.9ade5a9f10fe0p+0,
                    0x1.4353ce0866d9ep+1,
                    0x1.99facc66c5d03p+0,
                    0x1.38a922a307258p+1,
                    0x1.9ba03f5aeff52p+0,
                    0x1.4d2c6b84f7533p+1,
                    0x1.9ade5a9f25137p+0,
                    0x1.4353cdeb9ebf0p+1,
                    0x1.9c476e602a0c6p+0,
                    0x1.5650fdcd144c0p+1,
                    0x1.9ba03f5af1484p+0,
                    0x1.4d2c6b82bf80cp+1,
                    0x1.9cd91113eeec2p+0,
                    0x1.5ed9865589dffp+1,
                    0x1.9c476e602a216p+0,
                    0x1.5650fdccebac8p+1,
                    0x1.9d591113eeecbp+0,
                    0x1.66d98655889a8p+1,
                    0x1.9cd91113eeed6p+0,
                    0x1.5ed986558729bp+1,
                    0x1.9dca73673321ep+0,
                    0x1.6e610ddd100dap+1,
                    0x1.9d591113eeecdp+0,
                    0x1.66d98655886f1p+1,
                    0x1.9e2f962b267d9p+0,
                    0x1.757d7fa42c7e3p+1,
                    0x1.9dca73673321ep+0,
                    0x1.6e610ddd100b1p+1,
                };
                for (auto const& z : zeros)
                {
                    double t = x - z.hi;
                    // z.lo is lost if it is added to z.hi first
                    reassociation_barrier(t, "lgamma zero");
                    t -= z.lo;
                    if (t < z.begin || t > z.end)
                        continue;
                    double q = 0.;
                    for (int i = z.first; i < z.first + z.size; ++i)
                        q = q * t + coefficients[i];
                    // away from the zero, x minus the pole is exact
                    const double u = t / z.pole;
                    const double l = std::fabs(u) < 0.5 ? std::log1p(u) : std::log(std::fabs((x - std::nearbyint(z.hi)) / z.pole));
                    return t * q - l;
                }
                return fallback;
            }

            // lanes close to a zero are rare, so they are handled one by one
            template <class T, class A>
            XSIMD_INLINE batch<T, A> lgamma_near_zeros(batch<T, A> const& x, batch<T, A> const& r) noexcept
            {
                alignas(A::alignment()) T in[batch<T, A>::size];
                alignas(A::alignment()) T out[batch<T, A>::size];
                x.store_aligned(in);
                r.store_aligned(out);
                for (std::size_t i = 0; i < batch<T, A>::size; ++i)
                {
                    if (in[i] < T(-2) && in[i] > T(-19) && std::fabs(out[i]) < T(1))
                        out[i] = static_cast<T>(lgamma_near_zero(static_cast<double>(in[i]), static_cast<double>(out[i])));
                }
                return batch<T, A>::load_aligned(out);
            }


            template <class B>
            struct lgamma_impl;

            template <class A>
            struct lgamma_impl<batch<float, A>>
            {
                using batch_type = batch<float, A>;

                // 0 <= a < 2: expansions around the zeros at 1 and 2, and around
                // the minimum in between
                static XSIMD_INLINE batch_type below_two(const batch_type& a) noexcept
                {
                    // lgamma(a) = lgamma(a + 1) - log(a)
                    const auto shift = a <= batch_type(0.9f);
                    const auto near_two = (shift && a >= batch_type(0.7316f)) || a >= batch_type(1.7316f);
                    const auto near_min = !near_two && ((shift && a >= batch_type(0.2316f)) || (!shift && a >= batch_type(1.2316f)));
                    const batch_type tc = batch_type(1.46163213e+00f);
                    const batch_type one = batch_type(1.f);
                    batch_type r = batch_type(0.f);
                    if (any(shift))
                        r = -log(select(shift, a, one));
                    batch_type p = batch_type(0.f);
                    if (any(near_two))
                    {
                        const batch_type y = select(shift, one, batch_type(2.f)) - a;
                        const batch_type z = y * y;
                        const batch_type p1 = fma(fma(batch_type(6.98275631e-03f), z, batch_type(6.73484802e-02f)), z, batch_type(7.72156641e-02f));
                        const batch_type p2 = z * fma(fma(batch_type(4.11768444e-03f), z, batch_type(2.06395667e-02f)), z, batch_type(3.22467119e-01f));
                        p = select(near_two, fnma(y, batch_type(0.5f), fma(y, p1, p2)), p);
                    }
                    if (any(near_min))
                    {
                        const batch_type y = a - select(shift, tc - one, tc);
                        const batch_type q = fma(y * y, fma(fma(fma(fma(fma(batch_type(-9.89206228e-03f), y, batch_type(1.86483748e-02f)), y, batch_type(-3.28450352e-02f)), y, batch_type(6.46013096e-02f)), y, batch_type(-1.47586212e-01f)), y, batch_type(4.83836412e-01f)), fma(y, batch_type(-2.35939837e-08f), batch_type(-2.94064460e-11f)));
                        p = select(near_min, batch_type(-1.21486291e-01f) + q, p);
                    }
                    const auto rest = !near_two && !near_min;
                    if (any(rest))
                    {
                        const batch_type y = a - select(shift, batch_type(0.f), one);
                        const batch_type p1 = y * fma(fma(batch_type(4.95649040e-01f), y, batch_type(7.36789703e-01f)), y, batch_type(-7.72156641e-02f));
                        const batch_type p2 = fma(fma(fma(batch_type(-1.02995494e-02f), y, batch_type(2.10598111e-01f)), y, batch_type(1.10958421e+00f)), y, batch_type(1.f));
                        p = select(rest, fnma(y, batch_type(0.5f), p1 / p2), p);
                    }
                    return r + p;
                }

                // 2 <= a < 8, with y = a - trunc(a):
                // lgamma(a) = lgamma(2 + y) + log((y + 2) (y + 3) ... (a - 1))
                static XSIMD_INLINE batch_type below_eight(const batch_type& a) noexcept
                {
                    const batch_type y = a - trunc(a);
                    const batch_type p = y * fma(fma(fma(batch_type(1.19389519e-02f), y, batch_type(1.42851010e-01f)), y, batch_type(2.69987404e-01f)), y, batch_type(-7.72156641e-02f));
                    const batch_type q = fma(fma(fma(batch_type(3.75673687e-03f), y, batch_type(1.16058730e-01f)), y, batch_type(6.79650068e-01f)), y, batch_type(1.f));
                    batch_type z = batch_type(1.f);
                    for (int j = 6; j >= 2; --j)
                        z *= select(a >= batch_type(static_cast<float>(j + 1)), y + batch_type(static_cast<float>(j)), batch_type(1.f));
                    return fma(y, batch_type(0.5f), p / q) + log(z);
                }

                // a >= 8: Stirling
                static XSIMD_INLINE batch_type from_eight(const batch_type& a) noexcept
                {
                    const batch_type z = batch_type(1.f) / a;
                    const batch_type y = z * z;
                    const batch_type w = fma(z, fma(batch_type(-2.76129087e-03f), y, batch_type(8.33332464e-02f)), batch_type(4.18938547e-01f));
                    return fma(a - batch_type(0.5f), log(a) - batch_type(1.f), w);
                }

                static XSIMD_INLINE batch_type positive(const batch_type& a) noexcept
                {
                    const auto small = a < batch_type(2.f);
                    const auto large = a >= batch_type(8.f);
                    const auto mid = !small && !large;
                    batch_type r = batch_type(0.f);
                    // the placeholders keep the other lanes from raising exceptions
                    if (any(small))
                        r = select(small, below_two(select(small, a, batch_type(1.f))), r);
                    if (any(mid))
                        r = select(mid, below_eight(select(mid, a, batch_type(2.f))), r);
                    if (any(large))
                        r = select(large, from_eight(select(large, a, batch_type(8.f))), r);
                    return r;
                }

                static XSIMD_INLINE batch_type compute(const batch_type& x) noexcept
                {
                    const batch_type a = abs(x);
                    batch_type r = positive(a);
                    const auto negative = x < batch_type(0.f);
                    if (any(negative))
                    {
                        // Gamma(x) = -pi / (x sin(pi x) Gamma(-x)), and close to 1 / x
                        // for tiny x, where the product would underflow
                        const auto tiny = a < batch_type(0x1p-30f);
                        const batch_type s = abs(a * sin(a - nearbyint(a), trigo_pi_tag()));
                        const batch_type reflected = log(batch_type(3.14159265358979323846f) / select(tiny, batch_type(1.f), s)) - r;
                        r = select(negative, select(tiny, -log(a), reflected), r);
#ifndef XSIMD_NO_INFINITIES
                        // the negative integers; r above may be inf - inf there
                        r = select(negative && !tiny && s == batch_type(0.), constants::infinity<batch_type>(), r);
#endif
                        const auto cancelling = x < batch_type(-2.) && abs(r) < batch_type(1.);
                        if (any(cancelling))
                            r = lgamma_near_zeros(x, r);
                    }
#ifndef XSIMD_NO_INFINITIES
                    r = select(a == constants::infinity<batch_type>(), a, r);
#endif
#ifndef XSIMD_NO_NANS
                    r = select(isnan(x), x, r);
#endif
                    return r;
                }
            };

            template <class A>
            struct lgamma_impl<batch<double, A>>
            {
                using batch_type = batch<double, A>;

                // 0 <= a < 2: expansions around the zeros at 1 and 2, and around
                // the minimum in between
                static XSIMD_INLINE batch_type below_two(const batch_type& a) noexcept
                {
                    // lgamma(a) = lgamma(a + 1) - log(a)
                    const auto shift = a <= batch_type(0.9);
                    const auto near_two = (shift && a >= batch_type(0.7316)) || a >= batch_type(1.7316);
                    const auto near_min = !near_two && ((shift && a >= batch_type(0.2316)) || (!shift && a >= batch_type(1.2316)));
                    const batch_type tc = batch_type(1.46163214496836224576e+00);
                    const batch_type one = batch_type(1.);
                    batch_type r = batch_type(0.);
                    if (any(shift))
                        r = -log(select(shift, a, one));
                    batch_type p = batch_type(0.);
                    if (any(near_two))
                    {
                        const batch_type y = select(shift, one, batch_type(2.)) - a;
                        const batch_type z = y * y;
                        const batch_type p1 = fma(fma(fma(fma(fma(batch_type(2.52144565451257326939e-05), z, batch_type(2.20862790713908385557e-04)), z, batch_type(1.19270763183362067845e-03)), z, batch_type(7.38555086081402883957e-03)), z, batch_type(6.73523010531292681824e-02)), z, batch_type(7.72156649015328655494e-02));
                        const batch_type p2 = z * fma(fma(fma(fma(fma(batch_type(4.48640949618915160150e-05), z, batch_type(1.08011567247583939954e-04)), z, batch_type(5.10069792153511336608e-04)), z, batch_type(2.89051383673415629091e-03)), z, batch_type(2.05808084325167332806e-02)), z, batch_type(3.22467033424113591611e-01));
                        p = select(near_two, fnma(y, batch_type(0.5), fma(y, p1, p2)), p);
                    }
                    if (any(near_min))
                    {
                        const batch_type y = a - select(shift, tc - one, tc);
                        const batch_type z = y * y;
                        const batch_type w = z * y;
                        const batch_type p1 = fma(fma(fma(fma(batch_type(3.15632070903625950361e-04), w, batch_type(-1.40346469989232843813e-03)), w, batch_type(6.10053870246291332635e-03)), w, batch_type(-3.27885410759859649565e-02)), w, batch_type(4.83836122723810047042e-01));
                        const batch_type p2 = fma(fma(fma(fma(batch_type(-3.12754168375120860518e-04), w, batch_type(8.81081882437654011382e-04)), w, batch_type(-3.68452016781138256760e-03)), w, batch_type(1.79706750811820387126e-02)), w, batch_type(-1.47587722994593911752e-01));
                        const batch_type p3 = fma(fma(fma(fma(batch_type(3.35529192635519073543e-04), w, batch_type(-5.38595305356740546715e-04)), w, batch_type(2.25964780900612472250e-03)), w, batch_type(-1.03142241298341437450e-02)), w, batch_type(6.46249402391333854778e-02));
                        const batch_type q = z * p1 - (batch_type(-3.63867699703950536541e-18) - w * fma(y, p3, p2));
                        p = select(near_min, batch_type(-1.21486290535849611461e-01) + q, p);
                    }
                    const auto rest = !near_two && !near_min;
                    if (any(rest))
                    {
                        const batch_type y = a - select(shift, batch_type(0.), one);
                        const batch_type p1 = y * fma(fma(fma(fma(fma(batch_type(1.33810918536787660377e-02), y, batch_type(2.28963728064692451092e-01)), y, batch_type(9.77717527963372745603e-01)), y, batch_type(1.45492250137234768737e+00)), y, batch_type(6.32827064025093366517e-01)), y, batch_type(-7.72156649015328655494e-02));
                        const batch_type p2 = fma(fma(fma(fma(fma(batch_type(3.21709242282423911810e-03), y, batch_type(1.04222645593369134254e-01)), y, batch_type(7.69285150456672783825e-01)), y, batch_type(2.12848976379893395361e+00)), y, batch_type(2.45597793713041134822e+00)), y, batch_type(1.));
                        p = select(rest, fnma(y, batch_type(0.5), p1 / p2), p);
                    }
                    return r + p;
                }

                // 2 <= a < 8, with y = a - trunc(a):
                // lgamma(a) = lgamma(2 + y) + log((y + 2) (y + 3) ... (a - 1))
                static XSIMD_INLINE batch_type below_eight(const batch_type& a) noexcept
                {
                    const batch_type y = a - trunc(a);
                    const batch_type p = y * fma(fma(fma(fma(fma(fma(batch_type(3.19475326584100867617e-05), y, batch_type(1.84028451407337715652e-03)), y, batch_type(2.66422703033638609560e-02)), y, batch_type(1.46350472652464452805e-01)), y, batch_type(3.25778796408930981787e-01)), y, batch_type(2.14982415960608852501e-01)), y, batch_type(-7.72156649015328655494e-02));
                    const batch_type q = fma(fma(fma(fma(fma(fma(batch_type(7.32668430744625636189e-06), y, batch_type(7.77942496381893596434e-04)), y, batch_type(1.86459191715652901344e-02)), y, batch_type(1.71933865632803078993e-01)), y, batch_type(7.21935547567138069525e-01)), y, batch_type(1.39200533467621045958e+00)), y, batch_type(1.));
                    batch_type z = batch_type(1.);
                    for (int j = 6; j >= 2; --j)
                        z *= select(a >= batch_type(static_cast<double>(j + 1)), y + batch_type(static_cast<double>(j)), batch_type(1.));
                    return fma(y, batch_type(0.5), p / q) + log(z);
                }

                // a >= 8: Stirling
                static XSIMD_INLINE batch_type from_eight(const batch_type& a) noexcept
                {
                    const batch_type z = batch_type(1.) / a;
                    const batch_type y = z * z;
                    const batch_type w = fma(z, fma(fma(fma(fma(fma(batch_type(-1.63092934096575273989e-03), y, batch_type(8.36339918996282139126e-04)), y, batch_type(-5.95187557450339963135e-04)), y, batch_type(7.93650558643019558500e-04)), y, batch_type(-2.77777777728775536470e-03)), y, batch_type(8.33333333333329678849e-02)), batch_type(4.18938533204672725052e-01));
                    return fma(a - batch_type(0.5), log(a) - batch_type(1.), w);
                }

                static XSIMD_INLINE batch_type positive(const batch_type& a) noexcept
                {
                    const auto small = a < batch_type(2.);
                    const auto large = a >= batch_type(8.);
                    const auto mid = !small && !large;
                    batch_type r = batch_type(0.);
                    // the placeholders keep the other lanes from raising exceptions
                    if (any(small))
                        r = select(small, below_two(select(small, a, batch_type(1.))), r);
                    if (any(mid))
                        r = select(mid, below_eight(select(mid, a, batch_type(2.))), r);
                    if (any(large))
                        r = select(large, from_eight(select(large, a, batch_type(8.))), r);
                    return r;
                }

                static XSIMD_INLINE batch_type compute(const batch_type& x) noexcept
                {
                    const batch_type a = abs(x);
                    batch_type r = positive(a);
                    const auto negative = x < batch_type(0.);
                    if (any(negative))
                    {
                        // Gamma(x) = -pi / (x sin(pi x) Gamma(-x)), and close to 1 / x
                        // for tiny x, where the product would underflow
                        const auto tiny = a < batch_type(0x1p-70);
                        const batch_type s = abs(a * sin(a - nearbyint(a), trigo_pi_tag()));
                        const batch_type reflected = log(batch_type(3.14159265358979323846) / select(tiny, batch_type(1.), s)) - r;
                        r = select(negative, select(tiny, -log(a), reflected), r);
#ifndef XSIMD_NO_INFINITIES
                        // the negative integers; r above may be inf - inf there
                        r = select(negative && !tiny && s == batch_type(0.), constants::infinity<batch_type>(), r);
#endif
                        const auto cancelling = x < batch_type(-2.) && abs(r) < batch_type(1.);
                        if (any(cancelling))
                            r = lgamma_near_zeros(x, r);
                    }
#ifndef XSIMD_NO_INFINITIES
                    r = select(a == constants::infinity<batch_type>(), a, r);
#endif
#ifndef XSIMD_NO_NANS
                    r = select(isnan(x), x, r);
#endif
                    return r;
                }
            };
        }

        template <class A, class T>
        XSIMD_INLINE batch<T, A> lgamma(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            return detail::lgamma_impl<batch<T, A>>::compute(self);
        }

        // log
        /* origin: boost/simd/arch/common/simd/function/log.hpp */
        /*
         * ====================================================
         * copyright 2016 NumScale SAS
         *
         * Distributed under the Boost Software License, Version 1.0.
         * (See copy at http://boost.org/LICENSE_1_0.txt)
         * ====================================================
         */
        template <class A>
        XSIMD_INLINE batch<float, A> log(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<float, A>;
            using int_type = as_integer_t<float>;
            using i_type = batch<int_type, A>;
            batch_type x = self;
            i_type k(0);
            auto isnez = (self != batch_type(0.));
#ifndef XSIMD_NO_DENORMALS
            auto test = (self < constants::smallestposval<batch_type>()) && isnez;
            if (any(test))
            {
                k = select(batch_bool_cast<int_type>(test), k - i_type(23), k);
                x = select(test, x * batch_type(8388608ul), x);
            }
#endif
            i_type ix = ::xsimd::bitwise_cast<int_type>(x);
            ix += 0x3f800000 - 0x3f3504f3;
            k += (ix >> 23) - 0x7f;
            ix = (ix & i_type(0x007fffff)) + 0x3f3504f3;
            x = ::xsimd::bitwise_cast<float>(ix);
            batch_type f = --x;
            batch_type s = f / (batch_type(2.) + f);
            batch_type z = s * s;
            batch_type w = z * z;
            batch_type t1 = w * detail::horner<batch_type, 0x3eccce13, 0x3e789e26>(w);
            batch_type t2 = z * detail::horner<batch_type, 0x3f2aaaaa, 0x3e91e9ee>(w);
            batch_type R = t2 + t1;
            batch_type hfsq = batch_type(0.5) * f * f;
            batch_type dk = to_float(k);
            detail::reassociation_barrier(dk, "keep compensated k conversion before split log(2) scaling");
            batch_type r = fma(dk, constants::log_2hi<batch_type>(), fma(s, (hfsq + R), dk * constants::log_2lo<batch_type>()) - hfsq + f);
#ifdef __FAST_MATH__
            return r;
#else
            batch_type zz = select(isnez, select(self == constants::infinity<batch_type>(), constants::infinity<batch_type>(), r), constants::minusinfinity<batch_type>());
            return select(!(self >= batch_type(0.)), constants::nan<batch_type>(), zz);
#endif
        }

        template <class A>
        XSIMD_INLINE batch<double, A> log(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<double, A>;
            using int_type = as_integer_t<double>;
            using i_type = batch<int_type, A>;

            batch_type x = self;
            i_type hx = ::xsimd::bitwise_cast<int_type>(x) >> 32;
            i_type k(0);
            auto isnez = (self != batch_type(0.));
#ifndef XSIMD_NO_DENORMALS
            auto test = (self < constants::smallestposval<batch_type>()) && isnez;
            if (any(test))
            {
                k = select(batch_bool_cast<int_type>(test), k - i_type(54), k);
                x = select(test, x * batch_type(18014398509481984ull), x);
            }
#endif
            hx += 0x3ff00000 - 0x3fe6a09e;
            k += (hx >> 20) - 0x3ff;
            batch_type dk = to_float(k);
            detail::reassociation_barrier(dk, "keep compensated k conversion before split log(2) scaling");
            hx = (hx & i_type(0x000fffff)) + 0x3fe6a09e;
            x = ::xsimd::bitwise_cast<double>(hx << 32 | (i_type(0xffffffff) & ::xsimd::bitwise_cast<int_type>(x)));

            batch_type f = --x;
            batch_type hfsq = batch_type(0.5) * f * f;
            batch_type s = f / (batch_type(2.) + f);
            batch_type z = s * s;
            batch_type w = z * z;

            batch_type t1 = w * detail::horner<batch_type, 0x3fd999999997fa04ll, 0x3fcc71c51d8e78afll, 0x3fc39a09d078c69fll>(w);
            batch_type t2 = z * detail::horner<batch_type, 0x3fe5555555555593ll, 0x3fd2492494229359ll, 0x3fc7466496cb03dell, 0x3fc2f112df3e5244ll>(w);
            batch_type R = t2 + t1;
            batch_type r = fma(dk, constants::log_2hi<batch_type>(), fma(s, (hfsq + R), dk * constants::log_2lo<batch_type>()) - hfsq + f);
#ifdef __FAST_MATH__
            return r;
#else
            batch_type zz = select(isnez, select(self == constants::infinity<batch_type>(), constants::infinity<batch_type>(), r), constants::minusinfinity<batch_type>());
            return select(!(self >= batch_type(0.)), constants::nan<batch_type>(), zz);
#endif
        }

        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> log(const batch<std::complex<T>, A>& z, requires_arch<common>) noexcept
        {
            return batch<std::complex<T>, A>(log(abs(z)), atan2(z.imag(), z.real()));
        }

        // log2
        template <class A>
        XSIMD_INLINE batch<float, A> log2(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<float, A>;
            using int_type = as_integer_t<float>;
            using i_type = batch<int_type, A>;
            batch_type x = self;
            i_type k(0);
            auto isnez = (self != batch_type(0.));
#ifndef XSIMD_NO_DENORMALS
            auto test = (self < constants::smallestposval<batch_type>()) && isnez;
            if (any(test))
            {
                k = select(batch_bool_cast<int_type>(test), k - i_type(25), k);
                x = select(test, x * batch_type(33554432ul), x);
            }
#endif
            i_type ix = ::xsimd::bitwise_cast<int_type>(x);
            ix += 0x3f800000 - 0x3f3504f3;
            k += (ix >> 23) - 0x7f;
            ix = (ix & i_type(0x007fffff)) + 0x3f3504f3;
            x = ::xsimd::bitwise_cast<float>(ix);
            batch_type f = --x;
            batch_type s = f / (batch_type(2.) + f);
            batch_type z = s * s;
            batch_type w = z * z;
            batch_type t1 = w * detail::horner<batch_type, 0x3eccce13, 0x3e789e26>(w);
            batch_type t2 = z * detail::horner<batch_type, 0x3f2aaaaa, 0x3e91e9ee>(w);
            batch_type R = t1 + t2;
            batch_type hfsq = batch_type(0.5) * f * f;
            batch_type dk = to_float(k);
            detail::reassociation_barrier(dk, "prevent distributing multiplies through compensated exponent conversion");
            batch_type r = fma(fms(s, hfsq + R, hfsq) + f, constants::invlog_2<batch_type>(), dk);
#ifdef __FAST_MATH__
            return r;
#else
            batch_type zz = select(isnez, select(self == constants::infinity<batch_type>(), constants::infinity<batch_type>(), r), constants::minusinfinity<batch_type>());
            return select(!(self >= batch_type(0.)), constants::nan<batch_type>(), zz);
#endif
        }

        template <class A>
        XSIMD_INLINE batch<double, A> log2(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<double, A>;
            using int_type = as_integer_t<double>;
            using i_type = batch<int_type, A>;
            batch_type x = self;
            i_type hx = ::xsimd::bitwise_cast<int_type>(x) >> 32;
            i_type k(0);
            auto isnez = (self != batch_type(0.));
#ifndef XSIMD_NO_DENORMALS
            auto test = (self < constants::smallestposval<batch_type>()) && isnez;
            if (any(test))
            {
                k = select(batch_bool_cast<typename i_type::value_type>(test), k - i_type(54), k);
                x = select(test, x * batch_type(18014398509481984ull), x);
            }
#endif
            hx += 0x3ff00000 - 0x3fe6a09e;
            k += (hx >> 20) - 0x3ff;
            hx = (hx & i_type(0x000fffff)) + 0x3fe6a09e;
            x = ::xsimd::bitwise_cast<double>(hx << 32 | (i_type(0xffffffff) & ::xsimd::bitwise_cast<int_type>(x)));
            batch_type f = --x;
            batch_type s = f / (batch_type(2.) + f);
            batch_type z = s * s;
            batch_type w = z * z;
            batch_type t1 = w * detail::horner<batch_type, 0x3fd999999997fa04ll, 0x3fcc71c51d8e78afll, 0x3fc39a09d078c69fll>(w);
            batch_type t2 = z * detail::horner<batch_type, 0x3fe5555555555593ll, 0x3fd2492494229359ll, 0x3fc7466496cb03dell, 0x3fc2f112df3e5244ll>(w);
            batch_type R = t2 + t1;
            batch_type hfsq = batch_type(0.5) * f * f;
            batch_type hi = f - hfsq;
            hi = hi & ::xsimd::bitwise_cast<double>((constants::allbits<i_type>() << 32));
            batch_type lo = fma(s, hfsq + R, f - hi - hfsq);
            batch_type val_hi = hi * constants::invlog_2hi<batch_type>();
            batch_type val_lo = fma(lo + hi, constants::invlog_2lo<batch_type>(), lo * constants::invlog_2hi<batch_type>());
            batch_type dk = to_float(k);
            detail::reassociation_barrier(dk, "Kahan compensated log2 summation");
            batch_type w1 = dk + val_hi;
            detail::reassociation_barrier(w1, "Kahan compensated log2 summation");
            val_lo += (dk - w1) + val_hi;
            val_hi = w1;
            batch_type r = val_lo + val_hi;
#ifdef __FAST_MATH__
            return r;
#else
            batch_type zz = select(isnez, select(self == constants::infinity<batch_type>(), constants::infinity<batch_type>(), r), constants::minusinfinity<batch_type>());
            return select(!(self >= batch_type(0.)), constants::nan<batch_type>(), zz);
#endif
        }

        namespace detail
        {
            template <class T, class A>
            XSIMD_INLINE batch<T, A> logN_complex_impl(const batch<T, A>& z, typename batch<T, A>::value_type base) noexcept
            {
                using batch_type = batch<T, A>;
                using rv_type = typename batch_type::value_type;
                return log(z) / batch_type(rv_type(base));
            }
        }

        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> log2(batch<std::complex<T>, A> const& self, requires_arch<common>) noexcept
        {
            return detail::logN_complex_impl(self, std::log(2));
        }

        // log10
        /* origin: FreeBSD /usr/src/lib/msun/src/e_log10f.c */
        /*
         * ====================================================
         * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
         *
         * Developed at SunPro, a Sun Microsystems, Inc. business.
         * Permission to use, copy, modify, and distribute this
         * software is freely granted, provided that this notice
         * is preserved.
         * ====================================================
         */
        template <class A>
        XSIMD_INLINE batch<float, A> log10(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<float, A>;
            const batch_type
                ivln10hi(4.3432617188e-01f),
                ivln10lo(-3.1689971365e-05f),
                log10_2hi(3.0102920532e-01f),
                log10_2lo(7.9034151668e-07f);
            using int_type = as_integer_t<float>;
            using i_type = batch<int_type, A>;
            batch_type x = self;
            i_type k(0);
            auto isnez = (self != batch_type(0.));
#ifndef XSIMD_NO_DENORMALS
            auto test = (self < constants::smallestposval<batch_type>()) && isnez;
            if (any(test))
            {
                k = select(batch_bool_cast<int_type>(test), k - i_type(25), k);
                x = select(test, x * batch_type(33554432ul), x);
            }
#endif
            i_type ix = ::xsimd::bitwise_cast<int_type>(x);
            ix += 0x3f800000 - 0x3f3504f3;
            k += (ix >> 23) - 0x7f;
            ix = (ix & i_type(0x007fffff)) + 0x3f3504f3;
            x = ::xsimd::bitwise_cast<float>(ix);
            batch_type f = --x;
            batch_type s = f / (batch_type(2.) + f);
            batch_type z = s * s;
            batch_type w = z * z;
            batch_type t1 = w * detail::horner<batch_type, 0x3eccce13, 0x3e789e26>(w);
            batch_type t2 = z * detail::horner<batch_type, 0x3f2aaaaa, 0x3e91e9ee>(w);
            batch_type R = t2 + t1;
            batch_type dk = to_float(k);
            detail::reassociation_barrier(dk, "prevent distributing multiplies through compensated exponent conversion");
            batch_type hfsq = batch_type(0.5) * f * f;
            batch_type hibits = f - hfsq;
            hibits &= ::xsimd::bitwise_cast<float>(i_type(0xfffff000));
            batch_type lobits = fma(s, hfsq + R, f - hibits - hfsq);
            batch_type r = fma(dk, log10_2hi,
                               fma(hibits, ivln10hi,
                                   fma(lobits, ivln10hi,
                                       fma(lobits + hibits, ivln10lo, dk * log10_2lo))));
#ifndef XSIMD_NO_INFINITIES
            batch_type zz = select(isnez, select(self == constants::infinity<batch_type>(), constants::infinity<batch_type>(), r), constants::minusinfinity<batch_type>());
#else
            assert(all(isnez) && "Calling log10 on a batch with zero value while XSIMD_NO_INFINITIES is active");
            batch_type zz = r;
#endif
#ifndef XSIMD_NO_NANS
            return select(!(self >= batch_type(0.)), constants::nan<batch_type>(), zz);
#else
            assert(all(self >= batch_type(0.)) && "Calling log10 on a batch with negative value while XSIMD_NO_NANS is active");
            return zz;
#endif
        }

        template <class A>
        XSIMD_INLINE batch<double, A> log10(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<double, A>;
            const batch_type
                ivln10hi(4.34294481878168880939e-01),
                ivln10lo(2.50829467116452752298e-11),
                log10_2hi(3.01029995663611771306e-01),
                log10_2lo(3.69423907715893078616e-13);
            using int_type = as_integer_t<double>;
            using i_type = batch<int_type, A>;
            batch_type x = self;
            i_type hx = ::xsimd::bitwise_cast<int_type>(x) >> 32;
            i_type k(0);
            auto isnez = (self != batch_type(0.));
#ifndef XSIMD_NO_DENORMALS
            auto test = (self < constants::smallestposval<batch_type>()) && isnez;
            if (any(test))
            {
                k = select(batch_bool_cast<int_type>(test), k - i_type(54), k);
                x = select(test, x * batch_type(18014398509481984ull), x);
            }
#endif
            hx += 0x3ff00000 - 0x3fe6a09e;
            k += (hx >> 20) - 0x3ff;
            batch_type dk = to_float(k);
            detail::reassociation_barrier(dk, "prevent distributing multiplies through compensated exponent conversion");
            hx = (hx & i_type(0x000fffff)) + 0x3fe6a09e;
            x = ::xsimd::bitwise_cast<double>(hx << 32 | (i_type(0xffffffff) & ::xsimd::bitwise_cast<int_type>(x)));
            batch_type f = --x;
            batch_type s = f / (batch_type(2.) + f);
            batch_type z = s * s;
            batch_type w = z * z;
            batch_type t1 = w * detail::horner<batch_type, 0x3fd999999997fa04ll, 0x3fcc71c51d8e78afll, 0x3fc39a09d078c69fll>(w);
            batch_type t2 = z * detail::horner<batch_type, 0x3fe5555555555593ll, 0x3fd2492494229359ll, 0x3fc7466496cb03dell, 0x3fc2f112df3e5244ll>(w);
            batch_type R = t2 + t1;
            batch_type hfsq = batch_type(0.5) * f * f;
            batch_type hi = f - hfsq;
            hi = hi & ::xsimd::bitwise_cast<double>(constants::allbits<i_type>() << 32);
            batch_type lo = f - hi - hfsq + s * (hfsq + R);
            batch_type val_hi = hi * ivln10hi;
            batch_type y = dk * log10_2hi;
            batch_type val_lo = dk * log10_2lo + (lo + hi) * ivln10lo + lo * ivln10hi;
            batch_type w1 = y + val_hi;
            val_lo += (y - w1) + val_hi;
            val_hi = w1;
            batch_type r = val_lo + val_hi;
#ifdef __FAST_MATH__
            return r;
#else
            batch_type zz = select(isnez, select(self == constants::infinity<batch_type>(), constants::infinity<batch_type>(), r), constants::minusinfinity<batch_type>());
            return select(!(self >= batch_type(0.)), constants::nan<batch_type>(), zz);
#endif
        }

        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> log10(const batch<std::complex<T>, A>& z, requires_arch<common>) noexcept
        {
            return detail::logN_complex_impl(z, std::log(10));
        }

        // log1p
        /* origin: boost/simd/arch/common/simd/function/log1p.hpp */
        /*
         * ====================================================
         * copyright 2016 NumScale SAS
         *
         * Distributed under the Boost Software License, Version 1.0.
         * (See copy at http://boost.org/LICENSE_1_0.txt)
         * ====================================================
         */
        template <class A>
        XSIMD_INLINE batch<float, A> log1p(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<float, A>;
            using int_type = as_integer_t<float>;
            using i_type = batch<int_type, A>;
            const batch_type uf = self + batch_type(1.);
            auto isnez = (uf != batch_type(0.));
            i_type iu = ::xsimd::bitwise_cast<int_type>(uf);
            iu += 0x3f800000 - 0x3f3504f3;
            i_type k = (iu >> 23) - 0x7f;
            iu = (iu & i_type(0x007fffff)) + 0x3f3504f3;
            batch_type f = --(::xsimd::bitwise_cast<float>(iu));
            batch_type s = f / (batch_type(2.) + f);
            batch_type z = s * s;
            batch_type w = z * z;
            batch_type t1 = w * detail::horner<batch_type, 0x3eccce13, 0x3e789e26>(w);
            batch_type t2 = z * detail::horner<batch_type, 0x3f2aaaaa, 0x3e91e9ee>(w);
            batch_type R = t2 + t1;
            batch_type hfsq = batch_type(0.5) * f * f;
            batch_type dk = to_float(k);
            detail::reassociation_barrier(dk, "prevent distributing multiplies through compensated exponent conversion");
            /* correction term ~ log(1+x)-log(u), avoid underflow in c/u */
            batch_type c = select(batch_bool_cast<float>(k >= i_type(2)), batch_type(1.) - (uf - self), self - (uf - batch_type(1.))) / uf;
            batch_type r = fma(dk, constants::log_2hi<batch_type>(), fma(s, (hfsq + R), dk * constants::log_2lo<batch_type>() + c) - hfsq + f);
#ifdef __FAST_MATH__
            return r;
#else
            batch_type zz = select(isnez, select(self == constants::infinity<batch_type>(), constants::infinity<batch_type>(), r), constants::minusinfinity<batch_type>());
            return select(!(uf >= batch_type(0.)), constants::nan<batch_type>(), zz);
#endif
        }

        template <class A>
        XSIMD_INLINE batch<double, A> log1p(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<double, A>;
            using int_type = as_integer_t<double>;
            using i_type = batch<int_type, A>;
            const batch_type uf = self + batch_type(1.);
            auto isnez = (uf != batch_type(0.));
            i_type hu = ::xsimd::bitwise_cast<int_type>(uf) >> 32;
            hu += 0x3ff00000 - 0x3fe6a09e;
            i_type k = (hu >> 20) - 0x3ff;
            /* correction term ~ log(1+x)-log(u), avoid underflow in c/u */
            batch_type c = select(batch_bool_cast<double>(k >= i_type(2)), batch_type(1.) - (uf - self), self - (uf - batch_type(1.))) / uf;
            hu = (hu & i_type(0x000fffff)) + 0x3fe6a09e;
            batch_type f = ::xsimd::bitwise_cast<double>((hu << 32) | (i_type(0xffffffff) & ::xsimd::bitwise_cast<int_type>(uf)));
            f = --f;
            batch_type hfsq = batch_type(0.5) * f * f;
            batch_type s = f / (batch_type(2.) + f);
            batch_type z = s * s;
            batch_type w = z * z;
            batch_type t1 = w * detail::horner<batch_type, 0x3fd999999997fa04ll, 0x3fcc71c51d8e78afll, 0x3fc39a09d078c69fll>(w);
            batch_type t2 = z * detail::horner<batch_type, 0x3fe5555555555593ll, 0x3fd2492494229359ll, 0x3fc7466496cb03dell, 0x3fc2f112df3e5244ll>(w);
            batch_type R = t2 + t1;
            batch_type dk = to_float(k);
            detail::reassociation_barrier(dk, "prevent distributing multiplies through compensated exponent conversion");
            batch_type r = fma(dk, constants::log_2hi<batch_type>(), fma(s, hfsq + R, dk * constants::log_2lo<batch_type>() + c) - hfsq + f);
#ifdef __FAST_MATH__
            return r;
#else
            batch_type zz = select(isnez, select(self == constants::infinity<batch_type>(), constants::infinity<batch_type>(), r), constants::minusinfinity<batch_type>());
            return select(!(uf >= batch_type(0.)), constants::nan<batch_type>(), zz);
#endif
        }

        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> log1p(batch<std::complex<T>, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<std::complex<T>, A>;
            using real_batch = typename batch_type::real_batch;
            batch_type u = 1 + self;
            batch_type logu = log(u);
            batch_type res = select(u == batch_type(1.),
                                    self,
                                    select(u.real() <= real_batch(0.),
                                           logu,
                                           logu * self / (u - batch_type(1.))));
            // Im(log(1 + z)) = arg(1 + z) has the sign of Im(z). Restore it.
            return { res.real(), copysign(res.imag(), self.imag()) };
        }

        // mod
        template <class A, class T, class = std::enable_if_t<std::is_integral_v<T>>>
        XSIMD_INLINE batch<T, A> mod(batch<T, A> const& self, batch<T, A> const& other, requires_arch<common>) noexcept
        {
            return detail::apply([](T x, T y) noexcept -> T
                                 { return x % y; },
                                 self, other);
        }

        // nearbyint
        template <class A, class T, class = std::enable_if_t<std::is_integral_v<T>>>
        XSIMD_INLINE batch<T, A> nearbyint(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            return self;
        }
        namespace detail
        {
            template <class A, class T>
            XSIMD_INLINE batch<T, A> nearbyintf(batch<T, A> const& self) noexcept
            {
                using batch_type = batch<T, A>;
                batch_type s = bitofsign(self);
                batch_type v = self ^ s;
                batch_type t2n = constants::twotonmb<batch_type>();
                batch_type d0 = v + t2n;
                detail::reassociation_barrier(d0, "prevent collapsing (v + 2^n) - 2^n back to v");
                batch_type d = d0 - t2n;
                return s ^ select(v < t2n, d, v);
            }
        }
        template <class A>
        XSIMD_INLINE batch<float, A> nearbyint(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            return detail::nearbyintf(self);
        }
        template <class A>
        XSIMD_INLINE batch<double, A> nearbyint(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            return detail::nearbyintf(self);
        }

        // nearbyint_as_int
        template <class T, class A, class = std::enable_if_t<std::is_integral_v<T>>>
        XSIMD_INLINE batch<T, A> nearbyint_as_int(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            return self;
        }

        // nearbyint_as_int
        template <class A>
        XSIMD_INLINE batch<as_integer_t<float>, A>
        nearbyint_as_int(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            using U = as_integer_t<float>;
            return kernel::detail::apply_transform<U>([](float x) noexcept -> U
                                                      { return std::nearbyintf(x); },
                                                      self);
        }

        template <class A>
        XSIMD_INLINE batch<as_integer_t<double>, A>
        nearbyint_as_int(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            using U = as_integer_t<double>;
            return kernel::detail::apply_transform<U>([](double x) noexcept -> U
                                                      { return std::nearbyint(x); },
                                                      self);
        }

        // nextafter
        namespace detail
        {
            template <class T, class A, bool is_int = std::is_integral_v<T>>
            struct nextafter_kernel
            {
                using batch_type = batch<T, A>;

                static XSIMD_INLINE batch_type next(batch_type const& b) noexcept
                {
                    return b;
                }

                static XSIMD_INLINE batch_type prev(batch_type const& b) noexcept
                {
                    return b;
                }
            };

            template <class T, class A>
            struct bitwise_cast_batch;

            template <class A>
            struct bitwise_cast_batch<float, A>
            {
                using type = batch<int32_t, A>;
            };

            template <class A>
            struct bitwise_cast_batch<double, A>
            {
                using type = batch<int64_t, A>;
            };

            template <class T, class A>
            struct nextafter_kernel<T, A, false>
            {
                using batch_type = batch<T, A>;
                using int_batch = typename bitwise_cast_batch<T, A>::type;
                using int_type = typename int_batch::value_type;

                static XSIMD_INLINE batch_type next(const batch_type& b) noexcept
                {
                    batch_type n = ::xsimd::bitwise_cast<T>(::xsimd::bitwise_cast<int_type>(b) + int_type(1));
#ifdef __FAST_MATH__
                    return n;
#else
                    return select(b == constants::infinity<batch_type>(), b, n);
#endif
                }

                static XSIMD_INLINE batch_type prev(const batch_type& b) noexcept
                {
                    batch_type p = ::xsimd::bitwise_cast<T>(::xsimd::bitwise_cast<int_type>(b) - int_type(1));
#ifdef __FAST_MATH__
                    return p;
#else
                    return select(b == constants::minusinfinity<batch_type>(), b, p);
#endif
                }
            };
        }
        template <class A, class T>
        XSIMD_INLINE batch<T, A> nextafter(batch<T, A> const& from, batch<T, A> const& to, requires_arch<common>) noexcept
        {
            using kernel = detail::nextafter_kernel<T, A>;
            return select(from == to, from,
                          select(to > from, kernel::next(from), kernel::prev(from)));
        }

        // pow
        /* origin: boost/simd/arch/common/simd/function/pow.hpp*/
        /*
         * ====================================================
         * copyright 2016 NumScale SAS
         *
         * Distributed under the Boost Software License, Version 1.0.
         * (See copy at http://boost.org/LICENSE_1_0.txt)
         * ====================================================
         */
        template <class A, class T>
        XSIMD_INLINE batch<T, A> pow(batch<T, A> const& base, batch<T, A> const& exponent, requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            const auto zero = batch_type(0.);
            const auto one = batch_type(1.);
            const auto infinite_exponent = isinf(exponent);
            // x^(+/-0), 1^y, and (-1)^(+/-inf) all evaluate to 1.
            const auto unit_result = exponent == zero || base == one || (base == -one && infinite_exponent);
            const auto zero_pow_positive = base == zero && exponent > zero;
            const auto log_arg = select(zero_pow_positive, one, abs(base));
            // Compute exp(0) for unit results to avoid invalid conversions on WASM.
            const auto exp_arg = select(unit_result, zero, exponent * log(log_arg));
            auto z = select(zero_pow_positive, zero, exp(exp_arg));
            const auto negative_base = base < zero;
            // y is odd iff |y| - 2*trunc(|y|/2) == 1. Avoid subtracting one,
            // which can round large even exponents to an even integer.
            const auto abs_exponent = abs(exponent);
            const auto half_trunc = trunc(abs_exponent * T(0.5));
            const auto rem = abs_exponent - (half_trunc + half_trunc);
            const auto odd_exponent = rem == one;
            const auto int_exponent = (rem == zero) || odd_exponent;
            z = select(odd_exponent && negative_base, -z, z);
            const auto invalid = negative_base && !(int_exponent || infinite_exponent);
            return select(invalid, constants::nan<batch_type>(), z);
        }

        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> pow(const batch<std::complex<T>, A>& a, const batch<std::complex<T>, A>& z, requires_arch<common>) noexcept
        {
            using cplx_batch = batch<std::complex<T>, A>;
            using real_batch = typename cplx_batch::real_batch;
            real_batch absa = abs(a);
            real_batch arga = arg(a);
            real_batch x = z.real();
            real_batch y = z.imag();
            real_batch r = pow(absa, x);
            real_batch theta = x * arga;
            real_batch ze(0);
            auto cond = (y == ze);
            r = select(cond, r, r * exp(-y * arga));
            theta = select(cond, theta, theta + y * log(absa));
            auto sincosTheta = xsimd::sincos(theta);
            return select(absa == ze, cplx_batch(ze), cplx_batch(r * sincosTheta.second, r * sincosTheta.first));
        }

        template <class A, class T>
        inline batch<std::complex<T>, A> pow(const batch<std::complex<T>, A>& a, const batch<T, A>& z, requires_arch<common>) noexcept
        {
            using cplx_batch = batch<std::complex<T>, A>;

            auto absa = abs(a);
            auto arga = arg(a);
            auto r = pow(absa, z);

            auto theta = z * arga;
            auto sincosTheta = xsimd::sincos(theta);
            return select(absa == 0, cplx_batch(0), cplx_batch(r * sincosTheta.second, r * sincosTheta.first));
        }

        template <class A, class T>
        inline batch<std::complex<T>, A> pow(const batch<T, A>& a, const batch<std::complex<T>, A>& z, requires_arch<common>) noexcept
        {
            return pow(batch<std::complex<T>, A> { a, batch<T, A> {} }, z);
        }

        // reciprocal
        template <class T, class A, class = std::enable_if_t<std::is_floating_point_v<T>>>
        XSIMD_INLINE batch<T, A> reciprocal(batch<T, A> const& self,
                                            requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            return div(batch_type(1), self);
        }

        // reduce_add
        template <class A, class T>
        XSIMD_INLINE std::complex<T> reduce_add(batch<std::complex<T>, A> const& self, requires_arch<common>) noexcept
        {
            return { reduce_add(self.real()), reduce_add(self.imag()) };
        }

        template <class A, class T, class /*=std::enable_if_t<std::is_scalar_v<T>>*/>
        XSIMD_INLINE T reduce_add(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            alignas(A::alignment()) T buffer[batch<T, A>::size];
            self.store_aligned(buffer);
            T res = 0;
            for (T val : buffer)
            {
                res += val;
            }
            return res;
        }

        namespace detail
        {
            template <class T, T N>
            struct split_high
            {
                static constexpr T get(T i, T)
                {
                    return i < N ? (i + N) : ((i % N) + N);
                }
            };

            template <class Op, class A, class T>
            XSIMD_INLINE T reduce(Op, batch<T, A> const& self, std::integral_constant<unsigned, 1>) noexcept
            {
                return ::xsimd::kernel::first(self, A {});
            }

            template <class Op, class A, class T, unsigned Lvl>
            XSIMD_INLINE T reduce(Op op, batch<T, A> const& self, std::integral_constant<unsigned, Lvl>) noexcept
            {
                using index_type = as_unsigned_integer_t<T>;
                batch<T, A> split = swizzle(self, make_batch_constant<index_type, split_high<index_type, Lvl / 2>, A>());
                return reduce(op, op(split, self), std::integral_constant<unsigned, Lvl / 2>());
            }
        }

        // reduce_max
        template <class A, class T>
        XSIMD_INLINE T reduce_max(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            return detail::reduce([](batch<T, A> const& x, batch<T, A> const& y)
                                  { return max(x, y); },
                                  self, std::integral_constant<unsigned, batch<T, A>::size>());
        }

        // reduce_min
        template <class A, class T>
        XSIMD_INLINE T reduce_min(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            return detail::reduce([](batch<T, A> const& x, batch<T, A> const& y)
                                  { return min(x, y); },
                                  self, std::integral_constant<unsigned, batch<T, A>::size>());
        }

        // reduce_mul
        template <class A, class T>
        XSIMD_INLINE std::complex<T> reduce_mul(batch<std::complex<T>, A> const& self, requires_arch<common>) noexcept
        {
            // FIXME: could do better
            alignas(A::alignment()) std::complex<T> buffer[batch<std::complex<T>, A>::size];
            self.store_aligned(buffer);
            std::complex<T> res = 1;
            for (auto val : buffer)
            {
                res *= val;
            }
            return res;
        }

        template <class A, class T, class /*=std::enable_if_t<std::is_scalar_v<T>>*/>
        XSIMD_INLINE T reduce_mul(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            alignas(A::alignment()) T buffer[batch<T, A>::size];
            self.store_aligned(buffer);
            T res = 1;
            for (T val : buffer)
            {
                res *= val;
            }
            return res;
        }

        // remainder
        template <class A>
        XSIMD_INLINE batch<float, A> remainder(batch<float, A> const& self, batch<float, A> const& other, requires_arch<common>) noexcept
        {
            batch<float, A> q = nearbyint(self / other);
            detail::reassociation_barrier(q, "prevent pulling multiply back through rounded quotient");
            return fnma(q, other, self);
        }
        template <class A>
        XSIMD_INLINE batch<double, A> remainder(batch<double, A> const& self, batch<double, A> const& other, requires_arch<common>) noexcept
        {
            batch<double, A> q = nearbyint(self / other);
            detail::reassociation_barrier(q, "prevent pulling multiply back through rounded quotient");
            return fnma(q, other, self);
        }
        template <class A, class T, class = std::enable_if_t<std::is_integral_v<T>>>
        XSIMD_INLINE batch<T, A> remainder(batch<T, A> const& self, batch<T, A> const& other, requires_arch<common>) noexcept
        {
            auto mod = self % other;
            return select(mod <= other / 2, mod, mod - other);
        }

        // select
        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> select(batch_bool<T, A> const& cond, batch<std::complex<T>, A> const& true_br, batch<std::complex<T>, A> const& false_br, requires_arch<common>) noexcept
        {
            return { select(cond, true_br.real(), false_br.real()), select(cond, true_br.imag(), false_br.imag()) };
        }

        // sign
        template <class A, class T, class = std::enable_if_t<std::is_integral_v<T>>>
        XSIMD_INLINE batch<T, A> sign(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            batch_type res = select(self > batch_type(0), batch_type(1), batch_type(0)) - select(self < batch_type(0), batch_type(1), batch_type(0));
            return res;
        }

        namespace detail
        {
            template <class T, class A>
            XSIMD_INLINE batch<T, A> signf(batch<T, A> const& self) noexcept
            {
                using batch_type = batch<T, A>;
                batch_type res = select(self > batch_type(0.f), batch_type(1.f), batch_type(0.f)) - select(self < batch_type(0.f), batch_type(1.f), batch_type(0.f));
#ifdef XSIMD_NO_NANS
                return res;
#else
                return select(isnan(self), constants::nan<batch_type>(), res);
#endif
            }
        }

        template <class A>
        XSIMD_INLINE batch<float, A> sign(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            return detail::signf(self);
        }
        template <class A>
        XSIMD_INLINE batch<double, A> sign(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            return detail::signf(self);
        }
        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> sign(const batch<std::complex<T>, A>& z, requires_arch<common>) noexcept
        {
            using batch_type = batch<std::complex<T>, A>;
            using real_batch = typename batch_type::real_batch;
            auto rz = z.real();
            auto iz = z.imag();
            return select(rz != real_batch(0.),
                          batch_type(sign(rz)),
                          batch_type(sign(iz)));
        }

        // signnz
        template <class A, class T, class = std::enable_if_t<std::is_integral_v<T>>>
        XSIMD_INLINE batch<T, A> signnz(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            return (self >> (sizeof(T) * 8 - 1)) | batch_type(1.);
        }

        namespace detail
        {
            template <class T, class A>
            XSIMD_INLINE batch<T, A> signnzf(batch<T, A> const& self) noexcept
            {
                using batch_type = batch<T, A>;
#ifndef XSIMD_NO_NANS
                return select(isnan(self), constants::nan<batch_type>(), batch_type(1.) | (constants::signmask<batch_type>() & self));
#else
                return batch_type(1.) | (constants::signmask<batch_type>() & self);
#endif
            }
        }

        template <class A>
        XSIMD_INLINE batch<float, A> signnz(batch<float, A> const& self, requires_arch<common>) noexcept
        {
            return detail::signnzf(self);
        }
        template <class A>
        XSIMD_INLINE batch<double, A> signnz(batch<double, A> const& self, requires_arch<common>) noexcept
        {
            return detail::signnzf(self);
        }

        // sqrt
        template <class A, class T>
        XSIMD_INLINE batch<std::complex<T>, A> sqrt(batch<std::complex<T>, A> const& z, requires_arch<common>) noexcept
        {

            constexpr T csqrt_scale_factor = std::is_same_v<T, float> ? 6.7108864e7f : 1.8014398509481984e16;
            constexpr T csqrt_scale = std::is_same_v<T, float> ? 1.220703125e-4f : 7.450580596923828125e-9;
            using batch_type = batch<std::complex<T>, A>;
            using real_batch = batch<T, A>;
            real_batch x = z.real();
            real_batch y = z.imag();
            real_batch sqrt_x = sqrt(fabs(x));
            real_batch sqrt_hy = sqrt(0.5 * fabs(y));
            auto cond = (fabs(x) > real_batch(4.) || fabs(y) > real_batch(4.));
            x = select(cond, x * 0.25, x * csqrt_scale_factor);
            y = select(cond, y * 0.25, y * csqrt_scale_factor);
            real_batch scale = select(cond, real_batch(2.), real_batch(csqrt_scale));
            real_batch r = abs(batch_type(x, y));

            auto condxp = x > real_batch(0.);
            real_batch t0 = select(condxp, xsimd::sqrt(0.5 * (r + x)), xsimd::sqrt(0.5 * (r - x)));
            real_batch r0 = scale * fabs((0.5 * y) / t0);
            t0 *= scale;
            real_batch t = select(condxp, t0, r0);
            r = select(condxp, r0, t0);
            batch_type resg = select(y < real_batch(0.), batch_type(t, -r), batch_type(t, r));
            real_batch ze(0.);

            return select(y == ze,
                          select(x < ze,
                                 batch_type(ze, copysign(sqrt_x, y)),
                                 batch_type(sqrt_x, y)),
                          select(x == ze,
                                 select(y > ze, batch_type(sqrt_hy, sqrt_hy), batch_type(sqrt_hy, -sqrt_hy)),
                                 resg));
        }

        // tgamma

        namespace detail
        {
            /* origin: boost/simd/arch/common/detail/common/stirling_kernel.hpp */
            /*
             * ====================================================
             * copyright 2016 NumScale SAS
             *
             * Distributed under the Boost Software License, Version 1.0.
             * (See copy at http://boost.org/LICENSE_1_0.txt)
             * ====================================================
             */
            template <class B>
            struct stirling_kernel;

            template <class A>
            struct stirling_kernel<batch<float, A>>
            {
                using batch_type = batch<float, A>;
                static XSIMD_INLINE batch_type compute(const batch_type& x) noexcept
                {
                    return horner<batch_type,
                                  0x3daaaaab,
                                  0x3b638e39,
                                  0xbb2fb930,
                                  0xb970b359>(x);
                }

                static XSIMD_INLINE batch_type split_limit() noexcept
                {
                    return batch_type(bit_cast<float>(uint32_t(0x41d628f6)));
                }

                static XSIMD_INLINE batch_type large_limit() noexcept
                {
                    return batch_type(bit_cast<float>(uint32_t(0x420c28f3)));
                }
            };

            template <class A>
            struct stirling_kernel<batch<double, A>>
            {
                using batch_type = batch<double, A>;
                static XSIMD_INLINE batch_type compute(const batch_type& x) noexcept
                {
                    return horner<batch_type,
                                  0x3fb5555555555986ull, //   8.33333333333482257126E-2
                                  0x3f6c71c71b98c5fdull, //   3.47222221605458667310E-3
                                  0xbf65f72607d44fd7ull, //  -2.68132617805781232825E-3
                                  0xbf2e166b27e61d7cull, //  -2.29549961613378126380E-4
                                  0x3f49cc72592d7293ull //   7.87311395793093628397E-4
                                  >(x);
                }

                static XSIMD_INLINE batch_type split_limit() noexcept
                {
                    return batch_type(bit_cast<double>(uint64_t(0x4061e083ba3443d4)));
                }

                static XSIMD_INLINE batch_type large_limit() noexcept
                {
                    return batch_type(bit_cast<double>(uint64_t(0x4065800000000000)));
                }
            };

            /* origin: boost/simd/arch/common/simd/function/stirling.hpp */
            /*
             * ====================================================
             * copyright 2016 NumScale SAS
             *
             * Distributed under the Boost Software License, Version 1.0.
             * (See copy at http://boost.org/LICENSE_1_0.txt)
             * ====================================================
             */
            template <class T, class A>
            XSIMD_INLINE batch<T, A> stirling(const batch<T, A>& a) noexcept
            {
                using batch_type = batch<T, A>;
                const batch_type stirlingsplitlim = stirling_kernel<batch_type>::split_limit();
                const batch_type stirlinglargelim = stirling_kernel<batch_type>::large_limit();
                batch_type x = select(a >= batch_type(0.), a, constants::nan<batch_type>());
                batch_type w = batch_type(1.) / x;
                w = fma(w, stirling_kernel<batch_type>::compute(w), batch_type(1.));
                batch_type y = exp(-x);
                auto test = (x < stirlingsplitlim);
                batch_type z = x - batch_type(0.5);
                z = select(test, z, batch_type(0.5) * z);
                batch_type v = exp(z * log(abs(x)));
                y *= v;
                y = select(test, y, y * v);
                y *= constants::sqrt_2pi<batch_type>() * w;
#ifdef __FAST_MATH__
                return y;
#else
                y = select(isinf(x), x, y);
                return select(x > stirlinglargelim, constants::infinity<batch_type>(), y);
#endif
            }

            /* origin: boost/simd/arch/common/detail/common/gamma_kernel.hpp */
            /*
             * ====================================================
             * copyright 2016 NumScale SAS
             *
             * Distributed under the Boost Software License, Version 1.0.
             * (See copy at http://boost.org/LICENSE_1_0.txt)
             * ====================================================
             */
            template <class B>
            struct tgamma_kernel;

            template <class A>
            struct tgamma_kernel<batch<float, A>>
            {
                using batch_type = batch<float, A>;
                static XSIMD_INLINE batch_type compute(const batch_type& x) noexcept
                {
                    return horner<batch_type,
                                  0x3f800000UL, //  9.999999757445841E-01
                                  0x3ed87799UL, //  4.227874605370421E-01
                                  0x3ed2d411UL, //  4.117741948434743E-01
                                  0x3da82a34UL, //  8.211174403261340E-02
                                  0x3d93ae7cUL, //  7.211014349068177E-02
                                  0x3b91db14UL, //  4.451165155708328E-03
                                  0x3ba90c99UL, //  5.158972571345137E-03
                                  0x3ad28b22UL //  1.606319369134976E-03
                                  >(x);
                }
            };

            template <class A>
            struct tgamma_kernel<batch<double, A>>
            {
                using batch_type = batch<double, A>;
                static XSIMD_INLINE batch_type compute(const batch_type& x) noexcept
                {
                    return horner<batch_type,
                                  0x3ff0000000000000ULL, // 9.99999999999999996796E-1
                                  0x3fdfa1373993e312ULL, // 4.94214826801497100753E-1
                                  0x3fca8da9dcae7d31ULL, // 2.07448227648435975150E-1
                                  0x3fa863d918c423d3ULL, // 4.76367800457137231464E-2
                                  0x3f8557cde9db14b0ULL, // 1.04213797561761569935E-2
                                  0x3f5384e3e686bfabULL, // 1.19135147006586384913E-3
                                  0x3f24fcb839982153ULL // 1.60119522476751861407E-4
                                  >(x)
                        / horner<batch_type,
                                 0x3ff0000000000000ULL, //  1.00000000000000000320E00
                                 0x3fb24944c9cd3c51ULL, //  7.14304917030273074085E-2
                                 0xbfce071a9d4287c2ULL, // -2.34591795718243348568E-1
                                 0x3fa25779e33fde67ULL, //  3.58236398605498653373E-2
                                 0x3f8831ed5b1bb117ULL, //  1.18139785222060435552E-2
                                 0xBf7240e4e750b44aULL, // -4.45641913851797240494E-3
                                 0x3f41ae8a29152573ULL, //  5.39605580493303397842E-4
                                 0xbef8487a8400d3aFULL // -2.31581873324120129819E-5
                                 >(x);
                }
            };

            /* origin: boost/simd/arch/common/simd/function/gamma.hpp */
            /*
             * ====================================================
             * copyright 2016 NumScale SAS
             *
             * Distributed under the Boost Software License, Version 1.0.
             * (See copy at http://boost.org/LICENSE_1_0.txt)
             * ====================================================
             */
            template <class B>
            XSIMD_INLINE B tgamma_large_negative(const B& a) noexcept
            {
                B st = stirling(a);
                B p = floor(a);
                B sgngam = select(is_even(p), -B(1.), B(1.));
                B z = a - p;
                auto test2 = z < B(0.5);
                z = select(test2, z - B(1.), z);
                z = a * sin(z, trigo_pi_tag());
                z = abs(z);
                return sgngam * constants::pi<B>() / (z * st);
            }

            template <class B, class BB>
            XSIMD_INLINE B tgamma_other(const B& a, const BB& test) noexcept
            {
                B x = select(test, B(2.), a);
#ifndef XSIMD_NO_INFINITIES
                auto inf_result = (a == constants::infinity<B>());
                x = select(inf_result, B(2.), x);
#endif
                B z = B(1.);
                auto test1 = (x >= B(3.));
                while (any(test1))
                {
                    x = select(test1, x - B(1.), x);
                    z = select(test1, z * x, z);
                    test1 = (x >= B(3.));
                }
                test1 = (x < B(0.));
                while (any(test1))
                {
                    z = select(test1, z / x, z);
                    x = select(test1, x + B(1.), x);
                    test1 = (x < B(0.));
                }
                auto test2 = (x < B(2.));
                while (any(test2))
                {
                    z = select(test2, z / x, z);
                    x = select(test2, x + B(1.), x);
                    test2 = (x < B(2.));
                }
                x = z * tgamma_kernel<B>::compute(x - B(2.));
#ifndef XSIMD_NO_INFINITIES
                return select(inf_result, a, x);
#else
                return x;
#endif
            }
        }

        template <class A, class T>
        XSIMD_INLINE batch<T, A> tgamma(batch<T, A> const& self, requires_arch<common>) noexcept
        {
            using batch_type = batch<T, A>;
            auto nan_result = (self < batch_type(0.) && is_flint(self));
#ifndef XSIMD_NO_NANS
            nan_result = isnan(self) || nan_result;
#endif
            batch_type q = abs(self);
            auto test = (self < batch_type(-33.));
            batch_type r = constants::nan<batch_type>();
            if (any(test))
            {
                r = detail::tgamma_large_negative(q);
                if (all(test))
                    return select(nan_result, constants::nan<batch_type>(), r);
            }
            batch_type r1 = detail::tgamma_other(self, test);
            batch_type r2 = select(test, r, r1);
#ifdef __FAST_MATH__
            return r2;
#else
            return select(self == batch_type(0.), copysign(constants::infinity<batch_type>(), self), select(nan_result, constants::nan<batch_type>(), r2));
#endif
        }

    }

}

#endif
