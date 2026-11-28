---
title: "Wrap-up: the full pipeline playbook is now an issue on the inventory repo"
date: 2026-11-28T18:45:00-05:00
tags: [wrap-up, issue, docs]
---

The project is wrapping up. Everything we learned is now written up as **freestyle-inventory #31**, a
pipeline playbook to go with the site redesign in #30.

It covers:
- which Vision Intern pieces we used and how we extended them
- the selected pipeline, stage by stage, with its exact parameters
- every comparison table (all measured on the same 3 human-checked photos)
- how the phone quiz produced ground truth in about 20 minutes of tapping
- training and k8s plumbing
- failure cases and the honest n = 3 caveat
- a phased plan to build it into the inventory app: fixed camera, a `count(image)` contract, the reader,
  storing corrections, the retraining loop, and one-command re-scoring
- a list of gotchas we learned the hard way

It was written clean-room, from this repo's docs only. Anything about the inventory code is phrased as
a question for whoever implements it.
