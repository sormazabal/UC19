"""CLI entry point for UC19 Patient Digital Care & Adherence Agent.

Usage:
    python cli.py --patient demo --message "I forgot my morning dose, is that ok?"
    python cli.py --patient demo --message "I'm having thoughts of hurting myself" --brief
    python cli.py --patient demo --next-best-action
    python cli.py --patient demo --next-best-action --age 28 --adherence 0.60 --engagement 0.30
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv
load_dotenv()


def _level_banner(level: str) -> str:
    banners = {
        "EMERGENCY": "!!! EMERGENCY — CALL 911 !!!",
        "URGENT": "!! URGENT — IMMEDIATE ACTION REQUIRED !!",
        "FLAG": "! FLAG — HCP NOTIFICATION SENT",
        "OK": "OK",
    }
    return banners.get(level, level)


def cmd_check_in(args: argparse.Namespace) -> None:
    from care import pipeline
    from care.care_plan import build_care_plan

    care_plan = build_care_plan(args.patient)
    report = pipeline.run(
        patient_id=args.patient,
        message=args.message,
        care_plan=care_plan,
    )

    print(f"\n{'='*60}")
    print(f"  Triage: {_level_banner(report.triage.level)}")
    print(f"{'='*60}")

    if report.triage.reasons:
        print("Reasons:")
        for r in report.triage.reasons:
            print(f"  * {r}")
        print()

    if report.triage.patient_actions:
        print("Prescribed actions:")
        for a in report.triage.patient_actions:
            print(f"  >> {a}")
        print()

    print(f"Agent reply:\n  {report.conversation_turn.reply}\n")

    if report.conversation_turn.detected_concerns:
        print(f"Detected concerns: {', '.join(report.conversation_turn.detected_concerns)}\n")

    adh = report.adherence_metrics
    print(
        f"Adherence: 30d={adh['adherence_rate_30d']:.0%}  "
        f"7d={adh['adherence_rate_7d']:.0%}  "
        f"streak={adh['missed_dose_streak']}"
    )
    print(f"Next-best intervention: {report.next_best_action}\n")

    if args.brief:
        print("=" * 60)
        print("HCP ESCALATION BRIEF")
        print("=" * 60)
        print(report.escalation_brief)


def cmd_next_best_action(args: argparse.Namespace) -> None:
    from care import uplift
    from care.interventions import describe

    features = {
        "age": args.age,
        "regimen_complexity": args.complexity,
        "prior_adherence_30d": args.adherence,
        "side_effect_score": args.side_effects,
        "engagement_score": args.engagement,
    }

    try:
        arm, scores = uplift.next_best_action(features)
    except FileNotFoundError:
        print(
            "ERROR: Synthetic panel not found.\n"
            "Run: python scripts/generate_patients.py"
        )
        sys.exit(1)

    info = describe(arm)
    print(f"\n=== Next-Best Intervention for patient '{args.patient}' ===")
    print(f"Recommended:  {arm}")
    print(f"Description:  {info['description']}")
    print(f"Channel:      {info['channel']}")
    print(f"Best for:     {info['best_for']}")
    print()
    print("Per-arm CATE uplift scores:")
    for a, s in sorted(scores.items(), key=lambda x: -x[1]):
        marker = " <-- recommended" if a == arm else ""
        print(f"  {a:25s}  {s:+.3f}{marker}")
    if arm == "none":
        print("\n  -> All uplift scores <= 0: no intervention recommended (avoid fatigue)")


def main() -> None:
    p = argparse.ArgumentParser(
        description="UC19 Patient Digital Care & Adherence Agent — UCB",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--patient", default="demo", help="Patient ID (default: demo)")

    # Check-in mode
    p.add_argument("--message", help="Patient message text (triggers conversational check-in)")
    p.add_argument("--brief", action="store_true", help="Print full HCP escalation brief")

    # Next-best-action mode
    p.add_argument("--next-best-action", action="store_true", dest="nba",
                   help="Score next-best intervention for a patient")
    p.add_argument("--age", type=float, default=42.0, help="Patient age (default: 42)")
    p.add_argument("--complexity", type=int, default=2, metavar="1-4",
                   help="Regimen complexity 1-4 (default: 2)")
    p.add_argument("--adherence", type=float, default=0.75,
                   help="Prior 30d adherence 0-1 (default: 0.75)")
    p.add_argument("--side-effects", type=float, default=0.2, dest="side_effects",
                   help="Side-effect burden 0-1 (default: 0.2)")
    p.add_argument("--engagement", type=float, default=0.4,
                   help="Engagement score 0-1 (default: 0.4)")

    args = p.parse_args()

    if args.message:
        cmd_check_in(args)
    elif args.nba:
        cmd_next_best_action(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
