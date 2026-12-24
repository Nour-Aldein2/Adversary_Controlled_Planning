### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 0755b5dc-d2e6-11f1-a771-5f3f49168a19
   begin
       import Pkg
       Pkg.activate(Base.current_project())   # your Project.toml, found from notebooks/
       using AdversarialMDPs, Random
   end

# ╔═╡ 782747d0-ac9f-4974-991d-38a679d2f0cc
import AdversarialMDPs as ad

# ╔═╡ d44dab63-584c-412c-9c77-1c752d5263c5
md"""
## Create the room

The first step is to make the room where the players will operate.
"""

# ╔═╡ ddef0b3a-ff99-4e58-8e97-1b902716fd68
width, height = 5, 5

# ╔═╡ cd4869fe-b246-4bce-af4e-00a2e1bb68ac
walls = fill(false, height, width)

# ╔═╡ ce217ca2-1bba-4aee-9a4a-000b947b50f6
room = Room(walls, CartesianIndex(1, 1), [CartesianIndex(height, width)])

# ╔═╡ 3fcc5eb1-73d9-431d-a42f-58e713805d8c
md"""
## Create Players

Next, we create the sensors
"""

# ╔═╡ 1c8421c4-b9c8-495c-a70d-dc29a0481a45
rng = Xoshiro(7)

# ╔═╡ 5e84d997-4dad-4b72-8083-a00f45056dd9
sensors = random_sensors(rng, room, 1, 2)

# ╔═╡ 16840ced-9075-4036-8c0d-0ce4e93cfc02
for s in sensors
    println("Sensor at ", Tuple(s.position), " facing ", ad.DIRECTIONS[s.direction])
end

# ╔═╡ bef2a819-bc93-473f-a4e9-f0e5858de285
print_room(room, sensors)

# ╔═╡ ce28d9ea-e5e8-4e5c-ac6b-39c37084b0ec
md"""
Next is to create a robot
"""

# ╔═╡ f12f1fa0-212b-4307-8f6c-bf768ec23cf9
c = cost_vector(room, sensors[1])

# ╔═╡ 687e6fd7-71e4-4cef-aa74-270150289e04
length(c), count(!iszero, c)      # a small number, not 0

# ╔═╡ 6bda0702-bcd9-4b93-9a06-2ca8b7ecfde5
begin
	adv = ad.Adversary(room, sensors)
	println(size(adv.O))      # (64 * 16, 3) on your 8×8 room with 3 sensors
	println(typeof(adv.O))    # SparseMatrixCSC{Float64, Int64}
end

# ╔═╡ 2bf29090-467e-4c4c-8ff5-b1a3544e9bc5
begin
    sensors32 = sensor_placements(Xoshiro(7), room, 4, 4)
    adv32     = Adversary(room, sensors32)
    length(sensors32), [s.direction for s in sensors32[1:8]], size(adv32.O, 2)
end

# ╔═╡ 239052b7-c0c6-433a-b5a0-6f1eca0b2630
begin
    k  = size(adv32.O, 2)                     # number of sensors
    q1 = [1.0; zeros(k - 1)]                  # all weight on sensor 1
    mixed_cost(adv32, q1) == pure_cost(adv32, 1)
end

# ╔═╡ 1bb6e485-54f4-4d77-90a6-bf4bd0c07c5f


# ╔═╡ d637b2b2-f6c2-4933-bbba-c473c4857983
begin
    valLP, qLP, vLP = direct_lp(room, adv32)
    st = ad.state_index(room, room.start)
    best_reply = value_iteration(room, mixed_cost(adv32, qLP))[st]
    best_pure  = maximum(value_iteration(room, pure_cost(adv32, j))[st] for j in 1:size(adv32.O, 2))
    valLP, best_reply ≈ valLP, best_pure <= valLP + 1e-6
end

# ╔═╡ b221ef6a-2f4e-41e4-8c4e-fec426ce7491


# ╔═╡ cbbd07bf-4430-4e45-aeaa-916024ccdfdd
begin
    M2 = [34.0 4.0; 4.0 34.0]
    ad.master_lp(M2)
end

# ╔═╡ 0e6b2847-1d80-4e6f-8fce-412e7069b828
begin
    res2 = ad.single_oracle(M2)
    res2.value, res2.rows, res2.iter
end

# ╔═╡ a1d8dd69-470d-4be4-b945-6903a95103d4
begin
    Mrps = [0.0 1.0 -1.0; -1.0 0.0 1.0; 1.0 -1.0 0.0]
    resrps = ad.single_oracle(Mrps)
    resrps.value, resrps.p, resrps.q
end

# ╔═╡ 654ef37d-fcb0-4a49-a01f-34e86def7ee0
begin
    Mr    = rand(Xoshiro(1), 20, 5)
    resr  = ad.single_oracle(Mr)
    full  = ad.master_lp(Mr)[1]
    isapprox(resr.value, full; atol = 1e-5), length(resr.rows)
end

# ╔═╡ bab4eb9e-62b1-4970-a8dc-0456e37cdc20


# ╔═╡ Cell order:
# ╠═0755b5dc-d2e6-11f1-a771-5f3f49168a19
# ╠═782747d0-ac9f-4974-991d-38a679d2f0cc
# ╟─d44dab63-584c-412c-9c77-1c752d5263c5
# ╠═ddef0b3a-ff99-4e58-8e97-1b902716fd68
# ╠═cd4869fe-b246-4bce-af4e-00a2e1bb68ac
# ╠═ce217ca2-1bba-4aee-9a4a-000b947b50f6
# ╟─3fcc5eb1-73d9-431d-a42f-58e713805d8c
# ╠═1c8421c4-b9c8-495c-a70d-dc29a0481a45
# ╠═5e84d997-4dad-4b72-8083-a00f45056dd9
# ╠═16840ced-9075-4036-8c0d-0ce4e93cfc02
# ╠═bef2a819-bc93-473f-a4e9-f0e5858de285
# ╟─ce28d9ea-e5e8-4e5c-ac6b-39c37084b0ec
# ╠═f12f1fa0-212b-4307-8f6c-bf768ec23cf9
# ╠═687e6fd7-71e4-4cef-aa74-270150289e04
# ╠═6bda0702-bcd9-4b93-9a06-2ca8b7ecfde5
# ╠═2bf29090-467e-4c4c-8ff5-b1a3544e9bc5
# ╠═239052b7-c0c6-433a-b5a0-6f1eca0b2630
# ╠═1bb6e485-54f4-4d77-90a6-bf4bd0c07c5f
# ╠═d637b2b2-f6c2-4933-bbba-c473c4857983
# ╠═b221ef6a-2f4e-41e4-8c4e-fec426ce7491
# ╠═cbbd07bf-4430-4e45-aeaa-916024ccdfdd
# ╠═0e6b2847-1d80-4e6f-8fce-412e7069b828
# ╠═a1d8dd69-470d-4be4-b945-6903a95103d4
# ╠═654ef37d-fcb0-4a49-a01f-34e86def7ee0
# ╠═bab4eb9e-62b1-4970-a8dc-0456e37cdc20
