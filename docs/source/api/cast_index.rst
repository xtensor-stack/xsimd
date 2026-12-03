.. Copyright (c) 2016, Johan Mabille, Sylvain Corlay

   Distributed under the terms of the BSD 3-Clause License.

   The full license is in the file LICENSE, distributed with this software.

.. raw:: html

   <style>
   .rst-content table.docutils {
       width: 100%;
       table-layout: fixed;
   }

   table.docutils .line-block {
       margin-left: 0;
       margin-bottom: 0;
   }

   table.docutils code.literal {
       color: initial;
   }

   code.docutils {
       background: initial;
   }
   </style>


Type Conversion
===============

Cast:

+---------------------------------------+----------------------------------------------------+
| :cpp:func:`batch_cast`                | ``static_cast`` on batch types                     |
+---------------------------------------+----------------------------------------------------+
| :cpp:func:`bitwise_cast`              | ``reinterpret_cast`` on batch types                |
+---------------------------------------+----------------------------------------------------+
| :cpp:func:`batch_bool_cast`           | ``static_cast`` on batch predicate types           |
+---------------------------------------+----------------------------------------------------+

Conversion:

+---------------------------------------+----------------------------------------------------+
| :cpp:func:`to_float`                  | per slot conversion to floating point              |
+---------------------------------------+----------------------------------------------------+
| :cpp:func:`to_int`                    | per slot conversion to integer                     |
+---------------------------------------+----------------------------------------------------+
| :cpp:func:`widen`                     | per slot conversion to twice as big type           |
+---------------------------------------+----------------------------------------------------+

``batch_cast`` converts each lane's value using a scalar ``static_cast``.
``bitwise_cast`` instead preserves the stored bits and interprets them as the
destination type, without converting their numeric values. It keeps the same
architecture and register width, so changing the element size changes the number
of lanes.

The form ``batch_cast<T>(input)`` uses the input batch's architecture. To convert
between batches with different architectures, specify the destination architecture
as a second template argument. The batches must have the same number of lanes.
For example, with AVX2 enabled:

.. code-block:: c++

    using input_batch = xsimd::make_sized_batch_t<int32_t, 8>;
    using output_batch = xsimd::make_sized_batch_t<int16_t, 8>;
    const input_batch input(1, 2, 3, 4, 5, 6, 7, 8);
    const auto output = xsimd::batch_cast<int16_t, output_batch::arch_type>(input);

Each output lane is the scalar ``static_cast<int16_t>`` of the corresponding input
lane. Out-of-range floating-point to integer conversions have the same restrictions
as scalar ``static_cast``.

``widen`` converts to an element type twice as large and returns two batches on
the input architecture, each with half as many lanes. An explicit-architecture
``batch_cast`` can instead keep all lanes in one batch when a suitable wider
register is available; it does not split the result into two batches.

``compress`` packs the lanes selected by a mask at the front of a batch and zeroes
the remaining lanes. It changes neither the element type nor the architecture,
and does not perform a numeric conversion.

----

.. doxygengroup:: batch_conversion
   :project: xsimd
   :content-only:
