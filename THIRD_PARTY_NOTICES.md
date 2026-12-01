## MicroRTS engine and competition maps (GPL-3.0)

The native engine in `crates/microrts`, its competition Python bindings and
test oracle translate the behavior of Santiago Ontañón and the MicroRTS
contributors' Java engine. They target the WCCI organizer fork at
`drchangliu/MicroRTS`, commit `9826cc3fff5257e68d04498101d355efb4922d62`.
The four XML files in `python/micro_rts_rs/competition_maps` are copied
unchanged from that revision. The upstream project is licensed under GNU
GPL version 3; the full license accompanies this project as `LICENSE`.
This project's combined distribution is provided under GPL-3.0, with the
compatible MIT components below retaining their original notices.

[Original project](https://github.com/Farama-Foundation/MicroRTS) ·
[Competition fork and license](https://github.com/drchangliu/MicroRTS/blob/9826cc3fff5257e68d04498101d355efb4922d62/LICENSE)

This is an independent port; it is not an official MicroRTS release and has
no implied endorsement from the original authors or competition organizers.
The native engine is new Rust code translated from the Java implementation;
the original source's insertion-order and completion semantics are preserved.

## MicroRTS-Py and rl-algo-impls (MIT)

The GridNet checkpoint architecture in the Python adapter follows the
[MicroRTS-Py PPO GridNet experiment](https://github.com/Farama-Foundation/MicroRTS-Py/blob/91ae6f54c92d5f97abb34bcaff3013adc51cb687/experiments/ppo_gridnet.py).
The reference runner uses an external checkout of the upstream Python and Java
projects.

The DoubleCone actor and paper-plane input adapter follow Scott Goodfriend's
[RAISocketAI implementation](https://github.com/sgoodfriend/rl-algo-impls/tree/edc4fac96e794de34b253b9375d9bf0815a36b56/rl_algo_impls/microrts).

```
MIT License

Copyright (c) 2020 gym-microrts developers
Copyright (c) 2022 Farama Foundation
Copyright (c) 2023 Scott Goodfriend

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
