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

Bitwise Operators
=================

+---------------------------------------+----------------------------------------------------+
| :cpp:func:`bitwise_not`               | per slot bitwise not                               |
+---------------------------------------+----------------------------------------------------+
| :cpp:func:`bitwise_or`                | per slot bitwise or                                |
+---------------------------------------+----------------------------------------------------+
| :cpp:func:`bitwise_xor`               | per slot bitwise xor                               |
+---------------------------------------+----------------------------------------------------+
| :cpp:func:`bitwise_and`               | per slot bitwise and                               |
+---------------------------------------+----------------------------------------------------+
| :cpp:func:`bitwise_andnot`            | per slot bitwise and not                           |
+---------------------------------------+----------------------------------------------------+
| :cpp:func:`bitwise_lshift`            | per slot bitwise left shift                        |
+---------------------------------------+----------------------------------------------------+
| :cpp:func:`bitwise_rshift`            | per slot bitwise right shift                       |
+---------------------------------------+----------------------------------------------------+
| :cpp:func:`rotr`                      | per slot rotate right                              |
+---------------------------------------+----------------------------------------------------+
| :cpp:func:`rotl`                      | per slot rotate left                               |
+---------------------------------------+----------------------------------------------------+
| :cpp:func:`bit_deposit`               | scatter low bits into mask-selected positions      |
+---------------------------------------+----------------------------------------------------+
| :cpp:func:`bit_extract`               | gather mask-selected positions into the low bits   |
+---------------------------------------+----------------------------------------------------+
| :cpp:func:`popcount`                  | unsigned integral types only; per slot population  |
|                                       | count, returned as the same unsigned type          |
+---------------------------------------+----------------------------------------------------+

----

.. doxygengroup:: batch_bitwise
   :project: xsimd
   :content-only:

