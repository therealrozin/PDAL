/******************************************************************************
 * Copyright (c) 2019, Bradley J Chambers (brad.chambers@gmail.com)
 *
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following
 * conditions are met:
 *
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in
 *       the documentation and/or other materials provided
 *       with the distribution.
 *     * Neither the name of Hobu, Inc. or Flaxen Geo Consulting nor the
 *       names of its contributors may be used to endorse or promote
 *       products derived from this software without specific prior
 *       written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 * FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 * COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 * INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 * BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
 * OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
 * AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
 * OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY
 * OF SUCH DAMAGE.
 ****************************************************************************/

// PDAL implementation of the nearest-neighbor reciprocity criterion presented
// in T. Weyrich, M. Pauly, R. Keiser, S. Heinzle, S. Scandella, and M. Gross,
// “Post-processing of Scanned 3D Surface Data,” Proc. Eurographics Symp.
// Point-Based Graph. 2004, pp. 85–94, 2004.

#include "ReciprocityFilter.hpp"

#include <pdal/KDIndex.hpp>
#include <pdal/util/ProgramArgs.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <vector>

namespace pdal
{

using namespace Dimension;

namespace
{

// The stored neighbor IDs of one point.
struct Row
{
    const PointId* first;
    const PointId* last;

    const PointId* begin() const
        { return first; }
    const PointId* end() const
        { return last; }
};

// Return the percentage of the neighbors of i that do not have i as a
// neighbor.
template<typename Neighbors>
double reciprocity(PointId i, int knn, Neighbors neighbors)
{
    point_count_t uni(0);
    for (PointId j : neighbors(i))
    {
        // The query point is usually among its own neighbors. Skip it.
        if (j == i)
            continue;
        const auto nj = neighbors(j);
        if (std::find(nj.begin(), nj.end(), i) == nj.end())
            ++uni;
    }
    return 100.0 * uni / knn;
}

// Run process(i) for every point, splitting the points among the workers.
// Join every started worker before rethrowing a failure.
template<typename Process>
void runWorkers(point_count_t npoints, int maxThreads, Process process)
{
    const point_count_t threads =
        (std::min)(npoints, point_count_t(maxThreads));
    if (threads == 1)
    {
        for (PointId i = 0; i < npoints; ++i)
            process(i);
        return;
    }

    const point_count_t chunkSize = npoints / threads;
    const point_count_t extra = npoints % threads;
    std::vector<std::exception_ptr> errors(threads);
    std::atomic<bool> failed(false);
    std::vector<std::thread> threadList;
    threadList.reserve(threads);
    try
    {
        PointId start = 0;
        for (point_count_t t = 0; t < threads; ++t)
        {
            const PointId end = start + chunkSize + (t < extra);
            threadList.emplace_back([&, t, start, end]()
            {
                try
                {
                    for (PointId i = start; i < end && !failed; ++i)
                        process(i);
                }
                catch (...)
                {
                    errors[t] = std::current_exception();
                    failed = true;
                }
            });
            start = end;
        }
    }
    catch (...)
    {
        failed = true;
        for (auto& thread : threadList)
            thread.join();
        throw;
    }

    for (auto& thread : threadList)
        thread.join();
    for (auto& error : errors)
        if (error)
            std::rethrow_exception(error);
}

} // unnamed namespace

static StaticPluginInfo const s_info
{
    "filters.reciprocity",
    "Returns the percentage of neighbors that do NOT have the query point as a "
    "neighbor",
    "https://pdal.org/stages/filters.reciprocity.html"
};

CREATE_STATIC_STAGE(ReciprocityFilter, s_info)

std::string ReciprocityFilter::getName() const
{
    return s_info.name;
}

void ReciprocityFilter::addArgs(ProgramArgs& args)
{
    args.add("knn", "k-Nearest neighbors", m_knn, 8);
    args.add("threads",
        "Number of threads used to run this filter (must be positive)",
        m_threads, 1);
}

void ReciprocityFilter::addDimensions(PointLayoutPtr layout)
{
    layout->registerDim(Id::Reciprocity);
}

void ReciprocityFilter::prepared(PointTableRef table)
{
    if (m_threads < 1)
        throwError("The 'threads' option must be positive.");
}

void ReciprocityFilter::filter(PointView& view)
{
    // Build the shared index before workers access it.
    const KD3Index& kdi = view.build3dIndex();
    const point_count_t npoints = view.size();
    // Each neighbor list includes the query point.
    const point_count_t request = point_count_t(int64_t(m_knn) + 1);
    auto query = [&](PointId i) { return kdi.neighbors(i, request); };

    // Store every neighbor list if they fit in the budget, so that each is
    // queried once. If they don't fit, or memory runs out while storing
    // them, query neighbors as needed instead.
    const point_count_t count = (std::min)(npoints, request);
    std::unique_ptr<PointId[]> cache;
    if (m_knn >= 0 && npoints <= m_cacheBytes / sizeof(PointId) / count)
        cache.reset(new (std::nothrow) PointId[npoints * count]);
    if (cache)
    {
        try
        {
            runWorkers(npoints, m_threads, [&](PointId i)
            {
                const PointIdList row = query(i);
                std::copy(row.begin(), row.end(), cache.get() + i * count);
            });
        }
        catch (const std::bad_alloc&)
        {
            cache.reset();
        }
    }

    if (cache)
    {
        auto stored = [&](PointId i)
        {
            const PointId* row = cache.get() + i * count;
            return Row{row, row + count};
        };
        runWorkers(npoints, m_threads, [&](PointId i)
        {
            view.setField(Id::Reciprocity, i, reciprocity(i, m_knn, stored));
        });
    }
    else
    {
        runWorkers(npoints, m_threads, [&](PointId i)
        {
            view.setField(Id::Reciprocity, i, reciprocity(i, m_knn, query));
        });
    }
}

} // namespace pdal
