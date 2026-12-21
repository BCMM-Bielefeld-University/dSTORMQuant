// MIT License
//
// Copyright (c) 2021 Eleobert do Espírito Santo
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Source: dbscan.hpp of the dbscan library by Eleobert do Espírito Santo,
// https://github.com/Eleobert/dbscan (MIT). The upstream code is used unchanged apart from formatting and added includes.
// dSTORMQuant modifications (Copyright (c) 2026 Suraj Karki, Biochemistry and
// Molecular Medicine — Medical School OWL, Bielefeld University; MIT): the
// DbscanLabeledResult / dbscan_labeled additions, marked below.
// Used by the FINDER C++ port (FINDER: NoldAndreas/FINDER, MIT, Copyright (c)
// 2021 Andreas Nold). Provenance: repository ATTRIBUTION.md.

#pragma once

#include <cassert>
#include <cstddef>
#include <span>
#include <vector>
#include <cstdlib>

struct point2
{
    float x, y;
};

struct point3
{
    float x, y, z;
};

auto dbscan(const std::span<const point2>& data, float eps, int min_pts) -> std::vector<std::vector<size_t>>;
auto dbscan(const std::span<const point3>& data, float eps, int min_pts) -> std::vector<std::vector<size_t>>;

// template<size_t dim>
// auto dbscan(const std::span<float>& data, float eps, int min_pts)
// {
//     static_assert(dim == 2 or dim == 3, "This only supports either 2D or 3D points");
//     assert(data.size() % dim == 0);
    
//     if(dim == 2)
//     {
//         auto * const ptr = reinterpret_cast<float const*> (data.data());
//         auto points = std::span<const point2> 
//     }
// }

// ---- dSTORMQuant addition ----

/**
 * sklearn-compatible DBSCAN result: labels for all points plus core sample indices.
 * Core points have >= min_pts neighbors within eps (including self).
 * Border points are labeled with a cluster but are not cores; noise is -1.
 */
struct DbscanLabeledResult {
    std::vector<int> labels;
    std::vector<size_t> core_sample_indices;
};

auto dbscan_labeled(const std::span<const point2>& data, float eps, int min_pts) -> DbscanLabeledResult;
auto dbscan_labeled(const std::span<const point3>& data, float eps, int min_pts) -> DbscanLabeledResult;
