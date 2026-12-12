"""Optional online refresh of board / ISA source sessions. No builds or device access."""

from field_data import *
from bench_sessions import action, call, shell, tool, anchored
import build
import time

specs = {
    "z": (
        "zephyrproject-rtos/zephyr",
        "413b789deb391d3a37d06b463288a5fe765ee57e",
        "LICENSE",
        "Apache-2.0",
    ),
    "p": (
        "raspberrypi/pico-sdk",
        "a1438dff1d38bd9c65dbd693f0e5db4b9ae91779",
        "LICENSE.TXT",
        "BSD-3-Clause",
    ),
    "r": (
        "riscv/riscv-opcodes",
        "a97ddb2afb310d34f681ef0e41845a4130b5decb",
        "LICENSE",
        "BSD-3-Clause",
    ),
}
bindings = """
can microchip,mcp251xfd ti,tcan4x5x
serial nxp,lpuart renesas,smartbond-uart ti,cc23x0-uart silabs,gecko-usart
spi nordic,nrf-spim microchip,xec-qmspi atmel,sam-spi espressif,esp32-spi
sensor adi,adxl362 ams,tmd2620 avago,apds9253 ams,tsl2540 adi,adltc2990 avago,apds9306
i2c nordic,nrf-twim microchip,xec-i2c espressif,esp32-i2c infineon,cat1-i2c
mtd atmel,at24 atmel,at25 atmel,at45 fixed-partitions nordic,qspi-nor nxp,imx-flexspi-device
display ilitek,ili9340 maxim,max7219 nordic,nrf-led-matrix ftdi,ft800 galaxycore,gc9x01x
pwm nxp,ftm-pwm nordic,nrf-sw-pwm atmel,sam0-tcc-pwm microchip,xec-pwmbbled
timer st,stm32-timers nordic,nrf-grtc nuclei,systimer
watchdog nxp,fs26-wdog nxp,s32-swt ti,tps382x
adc espressif,esp32-adc atmel,sam-adc microchip,mcp356xr adi,max32-adc
ethernet nxp,enet-mac silabs,gecko-ethernet xlnx,axi-ethernet-1.00.a
gpio adi,max14915-gpio adi,max22190-gpio ambiq,gpio
flash_controller nordic,nrf-qspi st,stm32-qspi-nor renesas,ra-ospi-b-nor
"""
boards = """pico pico2 adafruit_feather_rp2040 arduino_nano_rp2040_connect amethyst_fpga adafruit_kb2040
pimoroni_interstate75 adafruit_qtpy_rp2040 adafruit_itsybitsy_rp2040 eetree_gamekit_rp2040
pimoroni_badger2040 pimoroni_keybow2040 pimoroni_servo2040 seeed_xiao_rp2040 sparkfun_micromod
sparkfun_promicro sparkfun_thingplus sparkfun_xrp_controller olimex_rp2350_xl
solderparty_rp2350_stamp melopero_shake_rp2040 garatronic_pybstick26_rp2040 pimoroni_plasma2350"""
isa = """rv_i rv_m rv64_i rv64_m rv_a rv64_a rv_zbb rv_zba rv_zbs rv_zbc rv_f rv_d rv64_f rv64_d rv_zfh rv_zicsr rv_zifencei rv_zicond rv_zawrs rv_zacas"""


def download(pair):
    k, path = pair
    repo, rev, _, lic = specs[k]
    url = f"https://github.com/{repo}/blob/{rev}/{path}"
    for n in range(3):
        try:
            txt = (
                get(url.replace("github.com", "raw.githubusercontent.com").replace("/blob/", "/"))
                .decode("utf-8")
                .replace("\r", "")
            )
            return k, path, url, lic, txt
        except requests.HTTPError as e:
            if e.response.status_code == 404:
                print("missing", path)
                return None
            if n == 2:
                raise
            time.sleep(2)


def dialogue(d, path, txt, q, a, q2, a2, i):
    # Text-only format challenges and realistic read-only source reviews.
    if d == "protected_formats":
        return [q + "\n\n" + path + "\n~~~\n" + txt + "~~~", a, q2, a2]
    if d == "omp":
        first = action(call("read", path=path))
        result = anchored(txt)[0]
    else:
        first = action(shell("cat " + path))
        result = txt
    return [q + " See " + path + ".", first, tool(result), a, q2, a2]


def binding(doc, i):
    props = doc.get("properties", {})
    if not props or not doc.get("compatible"):
        return
    fields = {
        k: {
            x: y
            for x, y in (v or {}).items()
            if x in ("required", "type", "default", "const", "enum", "deprecated")
        }
        for k, v in props.items()
    }
    required = [k for k, v in fields.items() if v.get("required")]
    default = {k: v["default"] for k, v in fields.items() if "default" in v}
    enum = {k: v["enum"] for k, v in fields.items() if "enum" in v}
    inc = doc.get("include", [])
    comp = doc["compatible"]
    name = next(iter(fields))
    opts = [
        (
            f"Porting {comp} to Zephyr. Extract the locally required properties and dependencies as JSON. Leave inherited constraints unresolved.",
            json.dumps(dict(compatible=comp, required=required, include=inc), indent=2),
            "Can I submit an overlay with only these properties?",
            "I would check the included bindings first. The list only covers explicit required flags here. Verify the bus, address cells and chosen board overlay in the merged zephyr.dts, then build the affected board target.",
        ),
        (
            f"Build a review table for {comp}. I need every top-level property declared here with its local type and whether required is explicitly true.",
            "| Property | Type here | Explicitly required |\n|---|---|---|\n"
            + "\n".join(
                "| "
                + k
                + " | "
                + v.get("type", "—")
                + " | "
                + ("yes" if v.get("required") else "no")
                + " |"
                for k, v in fields.items()
            ),
            "Now return only defaults and enums for my test generator. JSON please.",
            json.dumps(dict(defaults=default, enums=enum), indent=2),
        ),
        (
            f"Give me the literal compatible and property names for {comp} as a Python tuple and list. Only use this binding.",
            "~~~python\ncompatible = "
            + repr(comp)
            + "\nproperties = "
            + repr(list(fields))
            + "\n~~~",
            f"And the local constraints on {name}? Use YAML. Skip descriptions.",
            yaml.safe_dump({name: fields[name]}, sort_keys=False),
        ),
        (
            f"A DTS linter needs a compact JSON schema summary for {comp}. Preserve explicit type, enum, required, deprecated, default and const fields. Ignore child bindings and includes for now.",
            json.dumps(fields, indent=2),
            "Which includes are still outstanding? Return the include value as JSON or [] if absent.",
            json.dumps(inc),
        ),
        (
            f"List the direct keys under properties in the {comp} binding, one per line. Preserve spelling and order.",
            "\n".join(fields),
            "As a patch review comment, which of these carry explicit defaults? Can I assume other registers reset to zero?",
            (
                "Local defaults: " + json.dumps(default) + ". "
                if default
                else "There are no explicit defaults here. "
            )
            + "Check the peripheral reset table and driver initialization. A devicetree default describes configuration input, not the silicon reset state.",
        ),
    ]
    return opts[i % len(opts)]


def pico(txt, i):
    defs = dict(re.findall(r"(?m)^#define\s+(PICO_DEFAULT_\w+)[ \t]+(\d+)[ \t]*$", txt))
    if len(defs) < 3:
        return
    pins = {k[13:]: int(v) for k, v in defs.items() if k.endswith("_PIN")}
    by_pin = defaultdict(list)
    for k, v in pins.items():
        by_pin[v].append(k)
    repeats = {k: v for k, v in by_pin.items() if len(v) > 1}
    return [
        (
            "Extract the literal decimal PICO_DEFAULT_*_PIN definitions as JSON. Strip PICO_DEFAULT_ and keep the _PIN suffix.",
            json.dumps(pins, indent=2),
            "Any GPIO number listed more than once?",
            "Repeated pin numbers: "
            + json.dumps(repeats)
            + ". This is a lexical scan. Check the preprocessed target before assigning a conflict.",
        ),
        (
            "Make a C header review checklist. List all direct decimal PICO_DEFAULT_ macros, pins and instance numbers alike.",
            "\n".join(f"- [ ] {k} = {v}" for k, v in defs.items()),
            "Can you guarantee these values are active in our binary?",
            "No. Predefined macros and conditional compilation can change the defaults. Inspect the build flags and run the target preprocessor with -E -dM on a translation unit that includes the selected board.",
        ),
        (
            "Generate a GPIO cross-reference as CSV. Use only literal decimal PICO_DEFAULT_*_PIN entries, sorted numerically by GPIO.",
            "gpio,signal\n" + "\n".join(f"{n},{k}" for n in sorted(by_pin) for k in by_pin[n]),
            "Which definitions should I verify for the console? Return just the decimal UART macros as JSON.",
            json.dumps({k: int(v) for k, v in defs.items() if "UART" in k}, indent=2),
        ),
    ][i % 3]


def instructions(txt, i):
    rows = []
    for line in txt.splitlines():
        line = line.partition("#")[0].strip()
        if not line or line.startswith("$"):
            continue
        mnemonic, *terms = line.split()
        mask = match = 0
        for term in terms:
            if "=" not in term:
                continue
            key, val = term.split("=")
            hi, *lo = map(int, key.split(".."))
            low = lo[0] if lo else hi
            bits = ((1 << (hi - low + 1)) - 1) << low
            assert (mask & bits) == 0 and int(val, 0) << (low) <= bits
            mask |= bits
            match |= int(val, 0) << low
        if mask:
            rows.append((line, mnemonic, mask, match))
    return rows


def main():
    todo = [
        ("z", f"dts/bindings/{g}/{n}.yaml")
        for g, *names in (s.split() for s in bindings.strip().splitlines())
        for n in names
    ]
    todo += [("p", "src/boards/include/boards/" + n + ".h") for n in boards.split()]
    todo += [("r", "extensions/" + n) for n in isa.split()]
    for k, (repo, rev, path, lic) in specs.items():
        body = download((k, path))[-1]
        assert "License" in body or "Redistribution" in body
        (ROOT / "licenses").mkdir(exist_ok=True)
        (ROOT / "licenses" / (repo.split("/")[1] + ".txt")).write_bytes(body.encode())
    counter = build.Counter(build.DEFAULT_MODEL_DIR)
    tpl = build.load_template(build.DEFAULT_MODEL_DIR)
    ts = yaml.safe_load((SRC / "_toolsets.yaml").read_text("utf8"))
    out = defaultdict(list)
    counts = Counter()

    def push(d, key, sub, m, url, lic):
        item = chat(
            d + "-" + key, sub, m, url, lic, **({"toolset": d} if d != "protected_formats" else {})
        )
        tok = counter.count(build.render_chat(tpl, item, ts))
        if tok > 2048:
            return False
        out[d].append(item)
        counts[d] += tok
        return True

    with ThreadPoolExecutor(5) as pool:
        for i, res in enumerate(pool.map(download, todo)):
            if not res:
                continue
            k, path, url, lic, txt = res
            stem = Path(path).stem.replace(",", "-")
            if k == "r":
                rows = instructions(txt, i)
                for j in range(0, len(rows), 10):
                    block = rows[j : j + 10]
                    lines = "\n".join(r[0] for r in block)
                    data = {n: [f"0x{mask:08x}", f"0x{match:08x}"] for _, n, mask, match in block}
                    name = block[0][1]
                    mask, match = block[0][2:]
                    req = [
                        "Generate match constants for a disassembly unit test.",
                        "I am validating an RV decoder in simulation.",
                        "Prepare a decode table for a waveform viewer.",
                    ][i % 3]
                    q = (
                        req
                        + f" Use fixed fields only. Each JSON key is a mnemonic and each value is [mask, match] in 32-bit hex strings.\n{path}\n"
                        + lines
                    )
                    a = json.dumps(data, indent=2)
                    if i % 2:
                        q2 = f"Show the SystemVerilog predicate for {name}."
                        a2 = f"assign hit = (instr & 32'h{mask:08x}) == 32'h{match:08x};"
                    else:
                        q2 = f"Give one fixed-bit counterexample for {name}. Does this check operand legality?"
                        a2 = f"0x{match ^ 1:08x} flips bit 0, which the mask fixes. This only checks the encoding pattern. Operand and extension constraints need their own tests."
                    push(
                        "protected_formats",
                        stem + "-" + str(j),
                        "riscv_decoder",
                        [q, a, q2, a2],
                        url,
                        lic,
                    )
                continue
            if "SPDX-License-Identifier: " + lic not in txt:
                continue
            qas = binding(yaml.safe_load(txt), i) if k == "z" else pico(txt, i)
            if not qas:
                continue
            for d in sorted(
                ["codex", "omp", "protected_formats"],
                key=lambda d: (
                    counts[d] / {"codex": 24500, "omp": 18500, "protected_formats": 18000}[d]
                ),
            ):
                if counts[d] >= {"codex": 24500, "omp": 18500, "protected_formats": 18000}[d]:
                    continue
                if push(
                    d,
                    stem,
                    "zephyr_binding" if k == "z" else "pico_board",
                    dialogue(d, path, txt, *qas, i),
                    url,
                    lic,
                ):
                    break
    for d, items in out.items():
        save(d, "device_reviews", items)
    print(counts)


if __name__ == "__main__":
    main()
