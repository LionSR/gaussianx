# Equilibrium spin correlations for Fig. 3 of Xu et al. (2025).
using SpinMonteCarlo
using Random

const SMC = SpinMonteCarlo
@assert pkgversion(SMC) == v"1.2.2"

# The coordinates of A and B in cell (u,v) are (u+v,u-v) and (u+v+1,u-v).
function square_lattice(L, extent)
    sites = SMC.Site[]
    bonds = SMC.Bond[]
    at(u, v, s) = 2 * (mod(u, L) + L * mod(v, L)) + s
    for v in 0:L-1, u in 0:L-1
        for s in 1:2
            push!(sites, SMC.Site(at(u, v, s), s, Int[], Int[], [u+v+s-1, u-v], s, [u, v]))
        end
        a = at(u, v, 1)
        for (k, du, dv, dx, dy) in ((1, 0, 0, 1, 0), (2, -1, -1, -1, 0),
                                   (3, 0, -1, 0, 1), (3, -1, 0, 0, -1))
            push!(bonds, SMC.Bond(length(bonds)+1, k, a, at(u+du, v+dv, 2), [dx, dy]))
        end
    end
    lattice = SMC.Lattice([1. 1.; 1. -1.], [L, L], sites, bonds)
    @assert all(s -> length(unique(s.neighborsites)) == 4, sites)
    # Average the +d products on A and the inversion-related −d products on B.
    region = -extent:extent
    nvec = length(region)^2
    dst = Matrix{Int}(undef, 2L^2, nvec)
    for (j, (x, y)) in enumerate(Iterators.product(region, region))
        s = mod(x + y, 2)
        du, dv = (x+y-s) ÷ 2, (x-y-s) ÷ 2
        for v in 0:L-1, u in 0:L-1
            dst[at(u,v,1), j] = at(u+du, v+dv, 1+s)
            dst[at(u,v,2), j] = at(u-du, v-dv, 2-s)
        end
    end
    @assert dst[:, (nvec+1)÷2] == collect(1:2L^2)
    @assert L < length(region) || length(unique(dst[1, :])) == nvec
    return lattice, dst
end

function sample(L, T, seed, warmup, nblocks, width, extent)
    lattice, dst = square_lattice(L, extent)
    model = QuantumXXZ(lattice, 0.5, MersenneTwister(seed))
    J = ones(3)
    gamma = zeros(2)
    n = numsites(lattice)
    labels = zeros(Int, n)
    nvec = size(dst, 2)
    result = zeros(Float64, 2nvec+1, nblocks)
    for _ in 1:warmup
        loop_update!(model, T, J, J, gamma)
    end
    for k in 1:nblocks, _ in 1:width
        uf = loop_update!(model, T, J, J, gamma)
        measurements = SMC.improved_estimator(model, T, J, J, gamma, uf)
        @assert measurements["Sign"] == 1
        result[end, k] += measurements["Sign * Energy"] * n
        for i in 1:n
            labels[i] = SMC.clusterid(uf, i)
        end
        for j in 1:nvec
            direct = connected = 0
            @inbounds @simd for i in 1:n
                dest = dst[i, j]
                pair = model.spins[i] * model.spins[dest]
                direct += pair
                # Average over independent flips of distinct loops.
                connected += ifelse(labels[i] == labels[dest], pair, 0)
            end
            result[j, k] += direct
            result[nvec+j, k] += connected
        end
    end
    return result ./ (width*n)
end

for line in eachline(stdin)
    args = split(line)
    L, seed, warmup, nblocks, width = parse.(Int, args[1:5])
    T = parse(Float64, args[6])
    extent = parse(Int, args[7])
    values = sample(L, T, seed, warmup, nblocks, width, extent)
    write(stdout, values)
    flush(stdout)
end
