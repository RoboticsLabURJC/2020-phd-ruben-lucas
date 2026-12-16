# Ultimate Perception Network Benchmarking Report

This report provides an objective, multi-dimensional evaluation comparing the YOLOPv2 baseline and your newly retrained model.

## 1. Overall Key Performance Indicators (KPIs)

| Model                              |   Avg DA IoU |   Avg LL IoU | Center Success Rate (%)   | Failed Centers (%)   | Poor Lines (%)   | Good Lines (%)   | Poor DA (%)   | Good DA (%)   |
|:-----------------------------------|-------------:|-------------:|:--------------------------|:---------------------|:-----------------|:-----------------|:--------------|:--------------|
| Baseline (original-End-to-end.pth) |     0.354141 |    0.0767334 | 70.75%                    | 29.25%               | 75.12%           | 72.75%           | 100.00%       | 0.00%         |
| New Retrained (epoch-30)           |     0.961784 |    0.288774  | 82.81%                    | 17.19%               | 11.62%           | 93.62%           | 2.75%         | 97.25%        |

## 2. Performance Breakdown by CARLA Town

| Model                              | Town   |   DA IoU |     LL IoU | Center Success (%)   | Poor Lines (%)   | Poor DA (%)   |
|:-----------------------------------|:-------|---------:|-----------:|:---------------------|:-----------------|:--------------|
| Baseline (original-End-to-end.pth) | Town01 | 0.224822 | 0.0058161  | 56.8%                | 100.0%           | 100.0%        |
| Baseline (original-End-to-end.pth) | Town02 | 0.210129 | 0.00342662 | 50.2%                | 100.0%           | 100.0%        |
| Baseline (original-End-to-end.pth) | Town04 | 0.474644 | 0.17703    | 88.5%                | 31.0%            | 100.0%        |
| Baseline (original-End-to-end.pth) | Town06 | 0.506968 | 0.120661   | 87.5%                | 69.5%            | 100.0%        |
| New Retrained (epoch-30)           | Town01 | 0.968565 | 0.305568   | 83.0%                | 14.2%            | 3.5%          |
| New Retrained (epoch-30)           | Town02 | 0.969519 | 0.304174   | 73.5%                | 21.2%            | 2.0%          |
| New Retrained (epoch-30)           | Town04 | 0.937186 | 0.29438    | 86.5%                | 6.2%             | 3.5%          |
| New Retrained (epoch-30)           | Town06 | 0.971865 | 0.250974   | 88.2%                | 4.8%             | 2.0%          |

## 3. Geometry Analysis: Curves vs. Straights

| Model                              | Geometry/Direction   |   Samples |   DA IoU |    LL IoU | Center Success (%)   | Poor Lines (%)   |
|:-----------------------------------|:---------------------|----------:|---------:|----------:|:---------------------|:-----------------|
| Baseline (original-End-to-end.pth) | left                 |       539 | 0.303992 | 0.0714422 | 62.7%                | 77.6%            |
| Baseline (original-End-to-end.pth) | right                |       404 | 0.283304 | 0.0636933 | 61.1%                | 77.2%            |
| Baseline (original-End-to-end.pth) | straight             |       657 | 0.438842 | 0.089093  | 83.3%                | 71.8%            |
| New Retrained (epoch-30)           | left                 |       539 | 0.956922 | 0.29395   | 76.6%                | 14.8%            |
| New Retrained (epoch-30)           | right                |       404 | 0.952459 | 0.305032  | 76.0%                | 17.3%            |
| New Retrained (epoch-30)           | straight             |       657 | 0.971506 | 0.274531  | 92.1%                | 5.5%             |

## 4. Cross-Analysis: Curves vs. Straights per Town

### Lane Line IoU Comparison:
| Town   | Geometry   |   Baseline (original-End-to-end.pth) |   New Retrained (epoch-30) |
|:-------|:-----------|-------------------------------------:|---------------------------:|
| Town01 | left       |                           0.0042043  |                   0.28798  |
| Town01 | right      |                           0.00262681 |                   0.308505 |
| Town01 | straight   |                           0.00836942 |                   0.321423 |
| Town02 | left       |                           0.00446292 |                   0.325867 |
| Town02 | right      |                           0.00226761 |                   0.288901 |
| Town02 | straight   |                           0.00483794 |                   0.311734 |
| Town04 | left       |                           0.159764   |                   0.301679 |
| Town04 | right      |                           0.175681   |                   0.327164 |
| Town04 | straight   |                           0.199145   |                   0.248255 |
| Town06 | left       |                           0.126719   |                   0.261138 |
| Town06 | right      |                           0.132042   |                   0.311019 |
| Town06 | straight   |                           0.117849   |                   0.245078 |

### Post-processed Center Line Success Comparison:
| Town   | Geometry   | Baseline (original-End-to-end.pth)   | New Retrained (epoch-30)   |
|:-------|:-----------|:-------------------------------------|:---------------------------|
| Town01 | left       | 44.0%                                | 73.2%                      |
| Town01 | right      | 44.6%                                | 73.2%                      |
| Town01 | straight   | 72.7%                                | 95.5%                      |
| Town02 | left       | 47.4%                                | 71.1%                      |
| Town02 | right      | 47.8%                                | 72.9%                      |
| Town02 | straight   | 60.2%                                | 78.3%                      |
| Town04 | left       | 88.8%                                | 85.3%                      |
| Town04 | right      | 85.4%                                | 80.3%                      |
| Town04 | straight   | 91.7%                                | 95.0%                      |
| Town06 | left       | 72.8%                                | 76.3%                      |
| Town06 | right      | 100.0%                               | 100.0%                     |
| Town06 | straight   | 93.2%                                | 92.8%                      |

