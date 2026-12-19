<p align="center">
  <a href="https://gridlock-sentinel.netlify.app/"><img src="docs/sentinel/sentinel.svg" width="100%" alt="Gridlock Sentinel — Bengaluru parking intelligence and patrol planning. Team Sun Thunders, Gridlock Hackathon 2.0."></a>
</p>

<p align="center">
  <strong><a href="https://gridlock-sentinel.netlify.app/">Open the dashboard ↗</a></strong> &nbsp; · &nbsp;
  <a href="#the-eight-stop-patrol">Compare routes</a> &nbsp; · &nbsp;
  <a href="#run-locally">Run locally</a> &nbsp; · &nbsp;
  <a href="https://github.com/Adityacoderx/gridlock-sentinel/blob/main/pipeline.py">Python pipeline</a>
</p>

**If a patrol can visit only eight zones, where should it go first?**

**Gridlock Sentinel** ranks Bengaluru’s parking hotspots by shift and plans a route between them. Of **298,277 recorded violations** across 881 zones, the 50 highest-priority zones account for **184,423 (61.8%)**.

> **Try it in Command.** Select **Enter Command Center** and switch from **All Day** to **Morning**. Kamaraj Road leads the all-day queue. Between 6 am and noon, 5th Main Road takes the lead with 13,285 recorded violations, compared with 10,154 for the Kamaraj Road zone.

## The eight-stop patrol

Two zones on Kamaraj Road rank **first and seventh** for the day, yet their centers are only **317 meters apart**. The planner visits them back-to-back.

<img src="docs/sentinel/patrol.svg" width="100%" alt="Eight zones and the same central base. Visiting in priority order gives a 41.1 km loop. Nearest neighbor followed by 2-opt gives 31.0 km.">

In **Patrol → All Day → 8**, the planner starts at the center of the eight zones and repeatedly picks the nearest unvisited stop. It then uses **2-opt** to reverse sections of the route when doing so shortens the loop. Both routes return to the same base.

The planned loop is **24.7% shorter** than visiting in priority order. This comparison uses straight-line distances between coordinates. Actual driving distance depends on the road network.

## Explore the dashboard

| View | What to look for |
| --- | --- |
| **Command** | Switch from the heatmap to **Gi★ hot-spots** to see where high counts cluster across neighboring cells. |
| **Foresight** | Inspect the 22 rising zones. On Sahakar Nagar Road, recorded violations rose from **1,837 to 3,644** between the two halves of the study. |
| **Offenders** | Explore repeat violations through masked vehicle IDs. **711 vehicles** appear at least 10 times. |
| **Patrol** | Choose 5, 8, 10 or 12 stops and compare the route, distance and estimated shift time. |

<details>
<summary><strong>How the priority score and forecast work</strong></summary>

**Enforcement Priority Score (EPS)** combines log-scaled volume (40%), a severity and peak-hour impact estimate (30%), the share of days with violations (20%) and recent growth (10%). For individual shifts, the queue weights normalized shift volume at 55% and EPS at 45%.

**Forecast.** A gradient-boosted classifier uses the first 65% of recorded dates to predict which zones will rank in the top 100 by volume over the remaining dates. The pipeline keeps zones with at least 15 historical records and uses a stratified 70/30 train/test split across those zones. The [bundled results](https://github.com/Adityacoderx/gridlock-sentinel/blob/main/gridlock_data.js) report **0.944 ROC-AUC** on held-out zones.

**Watchlist.** A separate rule selects up to 22 zones with at least 50 records in the later half and a smoothed growth ratio of at least 1.8×. It ranks them by recent volume.

</details>

**Data scope.** Bengaluru Traffic Police (ASTraM), November 2023 to April 2024, covering 151 recorded days. The logs reflect where officers checked for violations, so the rankings need human review. Measuring congestion directly would require traffic speeds or travel times.

## Run locally

Open `index.html` in a browser or serve the repository with Python 3.

```bash
git clone https://github.com/Adityacoderx/gridlock-sentinel.git
cd gridlock-sentinel
python -m http.server 8000 --bind 127.0.0.1
```

Visit [127.0.0.1:8000](http://127.0.0.1:8000/). The dashboard runs in vanilla JavaScript with embedded data. Leaflet, map tiles and other external assets need an internet connection.

<details>
<summary><strong>Rebuild the data bundle with Python</strong></summary>

Use a separate working copy with an authorized `data_raw.csv` in the project root. Keep raw records out of Git. The [pipeline](https://github.com/Adityacoderx/gridlock-sentinel/blob/main/pipeline.py) reads `id`, `latitude`, `longitude`, `created_datetime`, `violation_type` (a JSON array of strings), `location`, `vehicle_type`, `police_station` and `vehicle_number`.

```bash
python -m pip install numpy pandas scikit-learn
python pipeline.py
```

The script overwrites `gridlock_data.js`. To display the new data, replace the inline `window.GRIDLOCK_DATA` assignment in [index.html](https://github.com/Adityacoderx/gridlock-sentinel/blob/main/index.html) with the generated assignment. The bundled enforcement statistics require a separate calculation for a new dataset.

</details>

---

**[Aditya Nadhediya](https://github.com/Adityacoderx)** · Team Sun Thunders · Flipkart Gridlock Hackathon 2.0 · Theme 1  
[Portfolio](https://aditya-nadhediya-personalportfolio.netlify.app/) · [LinkedIn](https://www.linkedin.com/in/adityanadhediya/)
