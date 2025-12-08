#!/usr/bin/env python3

import json
import os
from typing import Dict, List, Any
from event_model import event_model as em
from validator import validator_lite as vl

# Solvers
from algorithms.track_following import track_following


def main() -> None:
    """Main entry point for track reconstruction."""
    solutions: Dict[str, List[Any]] = {
        "track_following": []
    }
    validation_data: List[Dict[str, Any]] = []

    # Instantiate algorithm
    track_following_solver = track_following()

    # Iterate all events
    for (dirpath, dirnames, filenames) in os.walk("events"):
        for i, filename in enumerate(filenames):
            # Get an event
            with open(os.path.realpath(os.path.join(dirpath, filename))) as f:
                json_data = json.loads(f.read())
            event = em.event(json_data)

            # Do track reconstruction
            print(f"Reconstructing event {i}...")
            tracks = track_following_solver.solve(event)

            # Append the solution and json_data
            solutions["track_following"].append(tracks)
            validation_data.append(json_data)

    # Validate the solutions
    for k, v in sorted(solutions.items()):
        print(f"\nValidating tracks from {k}:")
        vl.validate_print(validation_data, v)
        print()


if __name__ == "__main__":
    main()
