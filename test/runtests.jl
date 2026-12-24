using AdversarialMDPs
using Test, Random, LinearAlgebra, SparseArrays
const AM = AdversarialMDPs

empty_room(h, w) = Room(fill(false, h, w), CartesianIndex(1, 1), [CartesianIndex(h, w)])

@testset "AdversarialMDPs" begin

    @testset "Actions and indexing" begin
        @test length(ACTIONS) == 16
        @test all(d in ACTIONS for d in DIRECTIONS)
        @test sort(unique(round.([AM.move_cost(a) for a in ACTIONS]; digits = 6))) ==
              round.([1, √2, √5]; digits = 6)
        room = empty_room(4, 5)
        @test all(AM.cell_of(room, AM.state_index(room, c)) == c for c in CartesianIndices(room.walls))
        idx = [AM.sa_index(room, s, a) for s in 1:length(room.walls) for a in 1:16]
        @test sort(idx) == 1:length(room.walls) * 16
    end

    @testset "Moves" begin
        room = empty_room(5, 5)
        @test !AM.is_valid_move(room, CartesianIndex(1, 1), CartesianIndex(-1, 0))   # off the map
        @test  AM.is_valid_move(room, CartesianIndex(1, 1), CartesianIndex(1, 2))
        walls = fill(false, 5, 5); walls[:, 3] .= true
        wall_room = Room(walls, CartesianIndex(1, 1), [CartesianIndex(5, 5)])
        @test !AM.is_valid_move(wall_room, CartesianIndex(3, 2), CartesianIndex(-1, 2)) # √5 over a wall
    end

    @testset "Sensor costs" begin
        room = empty_room(3, 3)
        s = Sensor(CartesianIndex(2, 1), 4, 2)                 # facing right, range 2
        cost(r, c) = AM.getting_observed_cost(room, s, CartesianIndex(r, c))
        @test cost(2, 2) == 20.0                               # adjacent
        @test cost(1, 2) == 20.0                               # adjacent, edge of the cone
        @test cost(2, 3) == 10.0                               # maximum range
        @test cost(1, 3) == 10.0                               # far layer, inside the cone
        @test cost(1, 1) == 0.0                                # 90° off
        @test cost(2, 1) == 0.0                                # the sensor's own cell
    end

    @testset "Adversary" begin
        room = empty_room(5, 5)
        sensors = sensor_placements(Xoshiro(1), room, 2, 3)
        adv = Adversary(room, sensors)
        k = length(sensors)
        @test k == 16
        @test size(adv.O) == (length(room.walls) * 16, k)
        @test mixed_cost(adv, [1.0; zeros(k - 1)]) ≈ pure_cost(adv, 1)
        j = findfirst(j -> nnz(adv.O[:, j]) > 0, 1:k)          # a sensor that sees something
        i = findfirst(!iszero, adv.O[:, j])                     # a move into its cone
        f = sparsevec([i], [1.0], length(adv.m))
        jb, v = best_response(adv, f)
        @test adv.O[i, jb] == maximum(adv.O[i, :])
        @test v ≈ adv.m[i] + maximum(adv.O[i, :])
    end

    @testset "Robot" begin
        room  = empty_room(5, 5)
        c     = get_move_cost_vector(room)
        v     = value_iteration(room, c)
        start = AM.state_index(room, room.start)
        @test v[start] ≈ 4√2                                   # four diagonal moves
        path = greedy_path(room, c, v)
        @test length(path) == 4
        f = path_to_f(room, path)
        @test dot(f, c) ≈ v[start]
        @test best_response(room, c) == f
    end

    @testset "Matrix games" begin
        val, p, q = master_lp([34.0 4.0; 4.0 34.0])
        @test val ≈ 19 atol = 1e-6
        @test p ≈ [0.5, 0.5] atol = 1e-6
        @test q ≈ [0.5, 0.5] atol = 1e-6
        rps = [0.0 1 -1; -1 0 1; 1 -1 0]
        @test single_oracle(rps).value ≈ 0 atol = 1e-6
        M = rand(Xoshiro(1), 20, 5)
        @test single_oracle(M).value ≈ master_lp(M)[1] atol = 1e-5
    end

    @testset "All three algorithms agree" begin
        room = create_random_room(Xoshiro(3), 8, 8, CartesianIndex(1, 1), [CartesianIndex(8, 8)])
        adv  = Adversary(room, sensor_placements(Xoshiro(4), room, 2, 3))
        v_lp, q_lp, _ = direct_lp(room, adv)
        @test single_oracle(room, adv).value ≈ v_lp atol = 1e-4
        @test double_oracle(room, adv).value ≈ v_lp atol = 1e-4
        st = AM.state_index(room, room.start)
        @test value_iteration(room, mixed_cost(adv, q_lp))[st] ≈ v_lp atol = 1e-4
    end
end