# Blood Strata

A port of [Strata](https://github.com/Niko1221/Strata) to the [Blood](https://github.com/anomalyco/blood)
programming language, to find out whether Blood runs AI models better than the original C++.

Strata runs models that are too big for a graphics card by spreading their weights over VRAM, RAM
and the SSD. Blood Strata starts with the part that decides where each weight goes and moves it there.

**It cannot run a model yet.** [docs/PORTING.md](docs/PORTING.md) lists what is ported and what is not.

## Results so far

**Accuracy:** the port gives the same answers as Strata 0.2.44, byte for byte, on 20,000 rounds of random
machines, budgets, expert profiles and caches.

**Speed:** no better so far. Median of five runs, nanoseconds per operation, on one 2.3 GHz Xeon cloud
machine with 4 virtual CPUs, Blood 0.0.25 against Clang 18 `-O3`, both for `x86-64-v3`:

| Operation | C++ | Blood |
| --- | ---: | ---: |
| Memory plan | 5.7 | 20.9 |
| Rank table, 20,480 experts | 34,938 | 37,906 |
| Three-tier plan | 59.8 | 64.8 |
| Rank a learned profile, 24,576 experts | 2,662,501 | 2,751,091 |
| Look up one expert | 1.0 | 3.1 |
| Copy one 1.38 MB expert | 229,381 | 239,597 |

The machine is shared, so differences under about 20% are noise. Blood also checks every addition for
overflow, which this C++ build does not.

These numbers do not answer the question yet. Placement takes microseconds and a token takes tens of
milliseconds, nearly all of it in the math kernels, which are not ported.

## Use it

Install [Blood 0.0.25](https://github.com/anomalyco/blood#get-started), then:

```sh
blood build -o blood-strata
./blood-strata plan --max-context 20480 --vram 12000000000
./blood-strata tier --vram-gib 12 --ram-gib 32 --layers 40 --experts 512 --slab-bytes 3096576
```

`plan` splits a card's memory between the KV cache and the expert cache. `tier` decides how many experts
go to VRAM, RAM and the SSD.

## Check it

```sh
blood test               # unit tests
parity/check.sh          # compare with the original Strata, byte for byte
parity/check.sh bench    # time both
```

`parity/check.sh` downloads Strata's source at a fixed commit and needs Git and Clang.

## License

MIT, the same as Strata, whose code this is derived from. See [LICENSE](LICENSE).
