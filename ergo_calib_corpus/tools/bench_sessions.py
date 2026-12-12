"""Generate synthetic agent dialogues with executable, self-contained host tests.
Input below is authored code only. No commands from the transcripts are run.
"""

from field_data import chat, save
from collections import defaultdict
import difflib, hashlib

# domain initial | subsystem | request | function | original expression | replacement | cases | review note
cases = r"""
c|timer|Our MCU uptime graph drops below zero after about 49 days. Both stamps are uint32 milliseconds and gaps are shorter than a period.|elapsed(now, then)|now - then|(now - then) & 0xffffffff|(3,4294967294):5;(700,700):0;(40,1):39|Modulo subtraction preserves a single wrap. Multiple whole periods cannot be recovered from two stamps.
o|adc|The temperature log spikes right at 0 °C. Decode the low 12 bits of each SPI word as two's complement. Upper nibble is status.|temperature_code(word)|word & 0xfff|((word & 0xfff) ^ 0x800) - 0x800|(0xafff,):-1;(0x800,):-2048;(0x7ff,):2047;(0xf000,):0|XOR moves the sign boundary to zero after subtracting the bias. Status bits never enter the signed field.
c|flash|The UF2 staging report misses the final erase page for odd image lengths. Empty images reserve nothing.|page_count(n, page)|n // page|(n + page - 1) // page|(4097,4096):2;(4096,4096):1;(0,512):0;(1,256):1|For positive page size and nonnegative length the integer ceiling keeps exact multiples unchanged.
o|dma|Calculate byte ranges for cache maintenance. Our allocator owns whole lines. Return a half-open interval, 32-byte alignment, nonempty buffer.|cache_span(addr, n)|(addr & ~31, (addr + n) & ~31)|(addr & ~31, (addr + n + 31) & ~31)|(31,2):(0,64);(64,32):(64,96);(103,2):(96,128)|Round the exclusive end up. Target-specific cache barriers and ownership still belong in the driver.
c|uart|My logic analyzer CSV calculates character rate as if UART had no overhead. Handle 7E1 and 8N2. Parity is a bool and stops is an integer.|chars_per_second(baud, data, parity, stops)|baud / data|baud / (1 + data + int(parity) + stops)|(115200,8,False,1):11520;(9600,7,True,1):960;(11000,8,False,2):1000|This is the ideal continuous rate including one start bit. Pauses between frames reduce goodput.
o|spi|A dual-channel ADC sends the high byte first. Return an unsigned 16-bit count and leave the caller's memoryview alone.|sample(buf)|int.from_bytes(buf[:2], 'little')|int.from_bytes(buf[:2], 'big')|(b'\x12\x34\xab',):4660;(b'\xff\x00',):65280;(b'\x00\x00',):0|Only the first two bytes contribute. The caller must already have validated the record length.
c|can|The capture viewer reports 15 bytes for a full CAN FD data field. Convert validated DLC codes 0 through 15 to their lengths.|payload_size(dlc)|dlc|dlc if dlc < 9 else (12,16,20,24,32,48,64)[dlc-9]|(15,):64;(8,):8;(9,):12;(12,):24;(0,):0|The lookup applies to FD frames. Keep classical CAN and remote-frame handling separate.
o|i2c|Our 7-bit I²C monitor labels writes to 0x50 as 0xa0. Split the first wire byte into address and read flag.|address_phase(b)|(b, bool(b & 1))|(b >> 1, bool(b & 1))|(160,):(80,False);(161,):(80,True);(0,):(0,False)|The direction bit occupies bit zero on the wire. Ten-bit addressing needs further state.
c|ihex|The Intel HEX emitter is rejected by the lab's file validator. Input is the decoded record bytes excluding the checksum. Return the trailing byte.|hex_checksum(record)|sum(record) & 255|(-sum(record)) & 255|(bytes.fromhex('00000001'),):255;(bytes.fromhex('020000040001'),):249;(bytes.fromhex('01000000ff'),):0|After appending the result the low byte of the record sum must vanish. This checks transmission errors only.
o|audio|Fix the unpacker for signed packed 24-bit little-endian PCM. Ignore bytes after the first sample.|pcm24(frame)|int.from_bytes(frame[:3], 'little')|int.from_bytes(frame[:3], 'little', signed=True)|(b'\xff\xff\xff',):-1;(b'\x00\x00\x80',):-8388608;(b'\xff\xff\x7f\x00',):8388607|Three bytes is the signed width here. A padded 32-bit container would need its alignment specified.
c|rtos|A nonzero delay below one kernel tick turns into a poll. Round positive millisecond requests up, keep a zero timeout as zero.|ticks(ms, hz)|ms * hz // 1000|(ms * hz + 999) // 1000|(1,100):1;(10,100):1;(0,128):0;(1001,128):129|This converts units. A scheduler that wakes on a tick boundary can still produce a shorter wall-clock wait.
o|fifo|There's a slot reserved to distinguish empty from full. Correct the free-space model for arbitrary ring sizes. Head is next write.|free_slots(head, tail, size)|(tail - head) % size|(tail - head - 1) % size|(0,0,7):6;(6,0,7):0;(2,5,7):2;(5,2,7):3|The reserved slot costs one entry even when head and tail coincide. No power-of-two assumption is needed.
c|fixed_point|Reproduce the DSP's Q1.15 multiply. Arithmetic right shift without rounding, saturating signed output. Negative full scale squared currently wraps on export.|qmul(a, b)|(a * b) >> 15|min(32767, max(-32768, (a * b) >> 15))|(-32768,-32768):32767;(-32768,32767):-32767;(16384,16384):8192;(-1,1):-1|The product uses the full intermediate precision. Positive one exceeds the maximum representable output by one code.
o|fpga|Our scoreboard treats a cycle of backpressure as an accepted AXI stream beat. Count transfers on rising edges using these valid, ready pairs.|transfers(edges)|sum(v for v, r in edges)|sum(bool(v and r) for v, r in edges)|([(1,0),(1,0),(1,1)],):1;([(0,1),(0,0)],):0;([(1,1),(1,1)],):2|Sample both handshake signals on the same edge. Payload stability during stalls needs a separate assertion.
c|gray|The asynchronous FIFO reference model emits binary instead of reflected Gray code. Encode a nonnegative pointer including its wrap bit.|gray(ptr)|ptr|ptr ^ (ptr >> 1)|(2,):3;(0,):0;(7,):4;(8,):12;(15,):8|Adjacent counts toggle one encoded bit. Synchronizer placement and physical bus skew still need timing review.
o|register|Emulate write-one-to-clear on bits named by w1c. Leave every other status bit intact even if the write data has ones there.|clear_status(old, data, w1c)|old & ~data|old & ~(data & w1c)|(255,255,15):240;(170,8,15):162;(255,0,255):255|The mask restricts the model to clearable positions. A mixed register with writable configuration fields needs additional semantics.
c|pwm|Bench plot is off by one count on short PWM periods. Edge aligned up-counter visits zero through ARR inclusive. PSC is also the raw register.|pwm_hz(clock, psc, arr)|clock / ((psc + 1) * arr)|clock / ((psc + 1) * (arr + 1))|(48000000,47,999):1000;(16000000,0,15):1000000;(8000000,7,99):10000|The caller supplies timer input frequency after clock tree multiplication. Center-aligned mode has a different period.
o|encoder|Fix shortest signed deltas for a 12-bit absolute encoder. At the exact half-turn prefer the negative direction.|motion(a, b)|(b - a) % 4096|(b - a + 2048) % 4096 - 2048|(0,4095):-1;(4095,0):1;(0,2048):-2048;(13,13):0|The signed interval is [-2048, 2047]. Faster motion requires a sampling constraint or additional information.
c|elf|Our ELF viewer accepts addresses in the zero-filled tail as backed by file data. For one PT_LOAD return the file offset or None.|file_offset(va, base, off, filesz, memsz)|off + va - base if base <= va < base + memsz else None|off + va - base if base <= va < base + filesz else None|(4100,4096,256,4,16):None;(4099,4096,256,4,16):259;(4095,4096,256,4,16):None|For a valid segment p_filesz bounds the bytes present on disk. The larger p_memsz controls the loaded extent.
o|ct|A flat-field corrected air ray should read zero. We store the dark image separately. Give me natural-log line integrals for valid positive corrected intensities.|attenuation(raw, flat, dark)|-math.log(raw / flat)|-math.log((raw - dark) / (flat - dark))|(60,110,10):math.log(2);(80,80,5):0;(35,110,10):math.log(4)|Dark current is additive. Subtract it from both observations before normalization. Invalid detector pixels need an explicit mask.
c|pcb|Board CT sample centers are drifting half a voxel when zoom changes. Return the center coordinate relative to the stack midpoint for zero-based indices.|center(i, count, pitch)|(i - count / 2) * pitch|(i - (count - 1) / 2) * pitch|(0,1,0.25):0;(1,4,0.125):-0.0625;(3,4,0.125):0.1875|The first and last sample centers span count minus one intervals. Both odd and even arrays stay symmetric.
o|pll|My synthesizer report drops the fractional divider before applying the VCO postscale. All arguments are positive integers, output in Hz.|output_hz(ref, whole, frac, modulus, post)|ref * (whole + frac // modulus) / post|ref * (whole * modulus + frac) / (modulus * post)|(10000000,24,1,4,2):121250000;(8000000,8,0,16,4):16000000;(4000000,20,3,8,1):81500000|Postponing division preserves the fractional contribution. This predicts nominal frequency without phase noise or reference error.
c|rf|The matching spreadsheet gives power dB for an amplitude ratio. Use voltage magnitude into equal impedances. Map a null to negative infinity.|gain_db(vout, vin)|10 * math.log10(abs(vout / vin))|20 * math.log10(abs(vout / vin)) if vout else -math.inf|(10,1):20;(-1,10):-20;(0,1):-math.inf;(2,2):0|Equal impedances make the power ratio proportional to squared voltage ratio. The input reference must be nonzero.
o|fft|Our real FFT preallocator forgot a bin. Size a one-dimensional rfft result for positive odd and even input lengths.|bins(n)|n // 2|n // 2 + 1|(8,):5;(7,):4;(1,):1;(1024,):513|DC occupies slot zero. The last bin is exactly Nyquist only when the input length is even.
c|cuda|We launch a tiled image kernel with a 2-D grid. Cover a partial right and bottom tile without adding a spare block for exact multiples. Dimensions are positive.|grid(w, h, bx, by)|(w // bx, h // by)|((w + bx - 1) // bx, (h + by - 1) // by)|(641,481,16,8):(41,61);(32,16,16,8):(2,2);(1,1,32,4):(1,1)|Tail threads still need bounds checks. This host calculation says nothing about barrier convergence in the device code.
o|storage|The RAID estimator treats packed 12-bit samples as bytes. Each row is independently byte padded. Count raw payload bytes.|packed_size(width, height)|width * height * 12 // 8|((width * 12 + 7) // 8) * height|(3,2):10;(4,3):18;(1,7):14;(0,1):0|Pad inside the row calculation. The file may have headers or larger DMA strides beyond this packed size.
c|sram|Memory report double counts interleaved banks. Convert a linear byte offset to bank and byte offset within that bank for 4-byte stripes.|locate(offset, banks)|(offset % banks, offset // banks)|((offset // 4) % banks, (offset // (4 * banks)) * 4 + offset % 4)|(3,4):(0,3);(4,4):(1,0);(19,4):(0,7);(28,3):(1,8)|The byte lane stays local to its word. Only the stripe number participates in bank selection.
o|power|Integrate battery charge in mAh from (time_s, current_mA) samples. Nonuniform cadence, piecewise linear interpolation.|charge(samples)|sum(y for x, y in samples) / 3600|sum((b-a)*(i+j) for (a,i),(b,j) in zip(samples, samples[1:])) / 7200|([(0,0),(3600,100)],):50;([(1,10)],):0;([(0,10),(1800,30),(5400,30)],):40|Use the trapezoid area of each interval with timestamps in ascending order. Charge and energy have different units.
c|logic|The CSV importer thinks each high sample is a rising edge. Initial level unknown. Return indices of observed low-to-high transitions only.|rises(bits)|[i for i,x in enumerate(bits) if x]|[i for i in range(1,len(bits)) if bits[i] and not bits[i-1]]|([1,1,0,1,1],):[3];([],):[];([0,1,0,1],):[1,3]|A capture starting high provides no previous sample. Edge timing is quantized to the capture period.
o|usb|USB descriptor dump loses non-ASCII manufacturer strings. Input is one valid type 3 string descriptor with optional trailing bytes, never descriptor zero.|usb_string(d)|d[2:].decode('latin1')|d[2:d[0]].decode('utf-16-le')|(b'\x06\x03A\x00\xa9\x03\xff',):'AΩ';(b'\x02\x03',):'';(b'\x04\x03Z\x00',):'Z'|bLength includes the two header bytes. Index zero is a language table and must be handled by the caller.
c|ecc|The memory scrub log reports the XOR word as the corrected-bit count. Count differing positions across a pair of unsigned ECC data words.|changed(a, b)|a ^ b|(a ^ b).bit_count()|(15,0):4;(170,85):8;(255,255):0;(0,2147483648):1|This is Hamming distance between observed words. It does not establish which bits a decoder repaired.
c|linker|Fix the ROM image budget. Initial values of .data get a flash load address even though the section runs from RAM. .bss is zero initialized. Ignore gaps.|flash_bytes(text, rodata, data, bss)|text + rodata + bss|text + rodata + data|(100,12,8,32):120;(0,0,0,4096):0;(120,0,16,0):136|Sum loadable payload once. Use the linker map for padding, vectors and metadata excluded from this simplified budget.
c|thermistor|The NTC divider converts 50 percent correctly but the slope is backwards. Fixed resistor goes to Vref and NTC to ground. Input ratio is strictly between 0 and 1.|ntc_ohm(ratio, fixed)|fixed * (1 - ratio) / ratio|fixed * ratio / (1 - ratio)|(0.25,3000):1000;(0.75,10000):30000;(0.5,4700):4700|The ADC sees the voltage across the NTC. An open or short needs separate rail detection.
c|optics|Fix the wavelength axis in the spectrometer export. Dispersion is nm per pixel, reference pixel is zero-based and may be fractional.|wavelength(pixel, reference, nm, scale)|nm + pixel * scale|nm + (pixel - reference) * scale|(512,512,532,0.25):532;(0,2.5,600,0.5):598.75;(3,1,450,-0.25):449.5|The calibration intercept is specified at the reference pixel. A linear fit here does not correct optical distortion.
c|trs|Seek to the first sample of trace k in a fixed-layout Inspector test file. There is a title and parameter block on every trace, including trace zero.|sample_offset(k, header, title, params, n)|header + k * n * 4|header + k * (title + params + 4*n) + title + params|(0,99,13,16,500):128;(1,99,13,16,500):2157;(2,12,0,0,10):92|The fixture stores float32. For another sample coding derive the byte width from its header.
c|hpc|Estimate BF16 hidden-state memory in GiB, one dense activation buffer. Current tool prints exactly half what nvidia-smi suggests.|gib(tokens, hidden)|tokens * hidden / 2**30|tokens * hidden * 2 / 2**30|(524288,8192):8;(65536,8192):1;(0,4096):0|BF16 occupies two bytes per scalar. Add weights, workspace and allocator overhead before choosing a batch limit.
c|crc|Our host-side SMBus PEC model disagrees with the 123456789 check vector. The caller gives the full byte stream, init 0, MSB first, polynomial 0x07. Fix the bit recurrence.|crc_step(x)|(x << 1) & 255|((x << 1) ^ (7 if x & 128 else 0)) & 255|(128,):7;(0,):0;(255,):249;(1,):2|Apply feedback from the outgoing high bit. The recurrence is one bit of the CRC, with byte XOR performed by the caller.
c|dsp|My IQ viewer conjugates every sample. Wire order is I then Q, each a signed integer. Preserve raw scale.|complex_sample(i, q)|complex(i, -q)|complex(i, q)|(2,-3):(2-3j);(0,1):1j;(1,0):1|The sign convention affects the direction of phase rotation. Check a known positive-frequency tone before interpreting an RF capture.
c|memory|An SDRAM timing script converts nanoseconds to cycles by rounding down. Respect the minimum delay in ns with clock frequency in MHz. Inputs are integer.|cycles(ns, mhz)|ns * mhz // 1000|(ns * mhz + 999) // 1000|(15,166):3;(10,200):2;(0,100):0;(45,133):6|This computes whole cycles for the time constraint only. Apply any separate minimum cycle count before encoding the controller field.
c|pcb_fab|Our drill chart export mixes mil and millimeter units. Return micrometers from a diameter in mils. Preserve fractional values.|diameter_um(mils)|mils * 25.4 / 1000|mils * 25.4|(10,):254;(5,):127;(0,):0|A mil is one thousandth of an inch. Fabrication tolerances and finished hole size still need separate fields.
""".strip().splitlines()


def call(name, **kwargs):
    return dict(name=name, arguments=kwargs)


def action(*calls, content=""):
    return dict(role="assistant", content=content, tool_calls=list(calls))


def tool(s):
    return dict(role="tool", content=s)


def shell(cmd):
    return call("shell", command=["bash", "-lc", cmd])


def anchored(text):
    a = [
        f"{i}#{hashlib.sha1(line.encode()).hexdigest()[:4]}"
        for i, line in enumerate(text.splitlines(), 1)
    ]
    return "\n".join(k + ":" + s for k, s in zip(a, text.splitlines())), a


def generate():

    out = defaultdict(list)
    for i, row in enumerate(cases):
        typ, area, q, sig, bad, good, tests, note = row.split("|")
        domain = {"c": "codex", "o": "omp"}[typ]
        name = sig.split("(")[0]
        file = area + "_model.py"
        code = ("import math\n\n" if "math." in good else "") + f"def {sig}:\n    return {bad}\n"
        change = code.replace("return " + bad, "return " + good)
        check = "import math\nfrom " + area + "_model import " + name + "\n\n"
        for pair in tests.split(";"):
            inputs, want = pair.split(":")
            check += f"assert {name}(*{inputs}) == {want}, {inputs}\n"
        if area == "crc":
            check += "x = 0\nfor b in b'123456789':\n    x ^= b\n    for _ in range(8):\n        x = crc_step(x)\nassert x == 0xf4\n"
        check += "print('PASS " + name + "')\n"
        chk = "check_" + area + ".py"

        def run(src):
            ns = {}
            exec(src, ns)
            try:
                exec(check.replace("from " + area + "_model import " + name, ""), ns)
            except AssertionError as ex:
                return f'Traceback (most recent call last):\n  File "/bench/{chk}", line 4, in <module>\n    {check.splitlines()[3]}\nAssertionError: {ex}'
            return "PASS " + name

        before = run(code)
        after = run(change)
        assert "AssertionError" in before and after.startswith("PASS"), area
        result = name + "(*" + tests.split(":")[0] + ")"
        oldns = {}
        newns = {}
        exec(code, oldns)
        exec(change, newns)
        observation = f"{result} changed from {eval(result, oldns)!r} to {eval(result, newns)!r}."
        cmd = "python " + chk
        diff = "\n".join(
            difflib.unified_diff(
                code.splitlines(), change.splitlines(), "a/" + file, "b/" + file, lineterm=""
            )
        )
        msgs = [
            q
            + [
                " Fix the model and run the check.",
                " Can you reproduce this and patch it?",
                " Please keep the public signature.",
                " Show me the regression before changing code.",
                " Repair this in the host simulator only.",
            ][i % 5]
        ]
        if typ == "c":
            if i % 3 == 0:
                msgs.extend(
                    [
                        action(
                            call(
                                "update_plan",
                                plan=[
                                    dict(step="Reproduce " + name, status="in_progress"),
                                    dict(step="Patch and verify", status="pending"),
                                ],
                            )
                        ),
                        tool("Plan updated"),
                    ]
                )
            if i % 3 == 1:
                msgs.extend(
                    [
                        action(shell("cat " + file), shell("cat " + chk)),
                        tool(code),
                        tool(check),
                        action(shell(cmd)),
                        tool(before),
                    ]
                )
            else:
                msgs.extend(
                    [
                        action(shell(cmd)),
                        tool(before),
                        action(shell("cat " + file + " " + chk)),
                        tool(code + check),
                    ]
                )
            patch = f"*** Begin Patch\n*** Update File: {file}\n@@\n def {sig}:\n-    return {bad}\n+    return {good}\n*** End Patch"
            msgs.extend(
                [
                    action(call("apply_patch", input=patch), content=note if i % 2 else ""),
                    tool("Success. Updated the following files:\nM " + file),
                ]
            )
            if i % 3 == 1:
                msgs.extend([action(shell(cmd)), tool(after)])
            else:
                msgs.extend(
                    [
                        action(
                            shell(cmd),
                            shell(
                                "diff -u --label a/"
                                + file
                                + " --label b/"
                                + file
                                + " <(git show HEAD:"
                                + file
                                + ") "
                                + file
                            ),
                        ),
                        tool(after),
                        tool(diff),
                    ]
                )
            if i % 3 == 0:
                msgs.extend(
                    [
                        action(
                            call(
                                "update_plan",
                                plan=[
                                    dict(step="Reproduce " + name, status="completed"),
                                    dict(step="Patch and verify", status="completed"),
                                ],
                            )
                        ),
                        tool("Plan updated"),
                    ]
                )
        else:
            tagged, anchors = anchored(code)
            if i % 3 == 1:
                msgs.extend(
                    [
                        action(call("grep", pattern="^def " + name, glob="*.py")),
                        tool(f"{file}:{len(anchors) - 1}:def {sig}:"),
                    ]
                )
            msgs.extend(
                [
                    action(call("bash", command=cmd)),
                    tool(before),
                    action(call("read", path=file), call("read", path=chk)),
                    tool(tagged),
                    tool(anchored(check)[0]),
                ]
            )
            edit = dict(op="replace", start=anchors[-1], end=anchors[-1], text="    return " + good)
            msgs.extend(
                [
                    action(call("edit", path=file, edits=[edit]), content=note if i % 2 else ""),
                    tool(diff),
                    action(call("bash", command=cmd)),
                    tool(after),
                ]
            )
        msgs.append(
            dict(
                role="assistant",
                content=f"Updated {file}. {observation} {chk} passes."
                + (" " + note if not i % 2 else ""),
            )
        )
        out[domain].append(chat(domain + "-fix-" + area, "host_" + area, msgs, toolset=domain))
    for d, items in out.items():
        save(d, "host_models", items)


if __name__ == "__main__":
    generate()
