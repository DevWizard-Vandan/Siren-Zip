# Siren-Zip EDI resource measurement handoff

The form asks for actual system resource values. The existing November 10
receipt estimates **0.000164687 kWh for the GPU alone** across a 24.445 s
headless decode window. Keep that measurement labeled GPU-only. This guide
defines the next measurement and leaves the meter readings open.

## Playback measurement on the jury laptop

1. Connect the laptop charger through the team's available plug-in energy
   meter. Record its model and displayed energy resolution. Keep the same
   charger, display brightness, volume, power mode and connected equipment
   across measurements. Note the battery charge and whether it is still
   charging. Let charging stabilize where possible.
2. Observe an idle comparison window with the same screen and power settings.
   Record start/end meter readings, elapsed seconds and any background task.
3. Open the verified timed Thor archive with the command below and let it
   play through. Repeat in the same measured window if one play is too short
   for the meter resolution. Record the count, whether the window includes
   app startup or gaps between replays, and anything abnormal.
4. Repeat the active and idle readings under the same conditions. Save the
   actual meter display photographs or exported log and the exact archive
   hash. Keep unsuccessful runs labeled in the record.

```powershell
Get-FileHash runs/archival_encoder_2026_11_12/Thor_archival_libaom_timeline_v5.neura -Algorithm SHA256
python scripts/play_hybrid_mvp.py runs/archival_encoder_2026_11_12/Thor_archival_libaom_timeline_v5.neura --device cpu
```

Record wall energy as `(end kWh − start kWh) × 1000` in Wh. The mean wall
power is `Wh × 3600 ÷ elapsed seconds`. If the meter resolution hides the
difference, extend the interval or record it as below measurement resolution.
An idle-adjusted estimate is optional. Use an equal-length idle window or
scale the idle mean power to the active elapsed time, and retain both raw
values. State clearly whether the meter includes the charger and display.

## Training energy measurement

Use a real run of the documented hybrid training command and record source
and run identifiers, device mode, settings, completed epochs and elapsed
seconds. Capture the meter's starting and ending values over that same
interval. Label partial or shortened trials with the exact completed work.
Report AV1 encoding energy separately from learned-model training energy.

| Run | Device, power mode and battery state | Start kWh | End kWh | Elapsed s | Work completed | Meter evidence |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Idle reference | | | | | | |
| Visible playback | | | | | | |
| Training | | | | | | |

The EDI checklist also calls for actual cost records, the institution's
plagiarism report, applicable consent or permission records and guide sign-off.
Keep these as pending until the team supplies dated evidence.
[Institutional records](SUBMISSION_REQUIREMENTS_2026_11_12.md).
