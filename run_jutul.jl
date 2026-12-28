
using JutulDarcy

if isempty(ARGS)
    error("Usage: julia run_jutul.jl MODEL.DATA")
end

input_file = abspath(ARGS[1])

if !isfile(input_file)
    error("Input file not found: $input_file")
end

println("Running: $input_file")

result = simulate_data_file(input_file)

println("Simulation completed.")
println(result)
