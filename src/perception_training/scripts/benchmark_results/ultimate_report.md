# Ultimate Perception Network Benchmarking Report

This report provides an objective, multi-dimensional evaluation comparing the YOLOPv2 baseline and your newly retrained model.

## 1. Overall Key Performance Indicators (KPIs)

| Model                        |   Avg DA IoU |   Avg LL IoU | Center Success Rate (%)   | Failed Centers (%)   | Poor Lines (%)   | Good Lines (%)   | Poor DA (%)   | Good DA (%)   |
|:-----------------------------|-------------:|-------------:|:--------------------------|:---------------------|:-----------------|:-----------------|:--------------|:--------------|
| Baseline (retrained_v19.pth) |     0.939769 |     0.304009 | 81.06%                    | 18.94%               | 11.88%           | 91.62%           | 7.31%         | 92.69%        |
| New Retrained (epoch-30)     |     0.939769 |     0.27159  | 82.25%                    | 17.75%               | 15.06%           | 91.19%           | 7.31%         | 92.69%        |

## 2. Performance Breakdown by CARLA Town

| Model                        | Town   |   DA IoU |   LL IoU | Center Success (%)   | Poor Lines (%)   | Poor DA (%)   |
|:-----------------------------|:-------|---------:|---------:|:---------------------|:-----------------|:--------------|
| Baseline (retrained_v19.pth) | Town01 | 0.963907 | 0.306301 | 82.5%                | 15.8%            | 4.2%          |
| Baseline (retrained_v19.pth) | Town02 | 0.962997 | 0.305163 | 70.0%                | 25.2%            | 3.2%          |
| Baseline (retrained_v19.pth) | Town04 | 0.900427 | 0.323794 | 86.8%                | 6.0%             | 17.8%         |
| Baseline (retrained_v19.pth) | Town06 | 0.931747 | 0.280778 | 85.0%                | 0.5%             | 4.0%          |
| New Retrained (epoch-30)     | Town01 | 0.963907 | 0.262168 | 82.0%                | 23.8%            | 4.2%          |
| New Retrained (epoch-30)     | Town02 | 0.962997 | 0.256096 | 70.5%                | 30.2%            | 3.2%          |
| New Retrained (epoch-30)     | Town04 | 0.900427 | 0.30212  | 89.2%                | 5.8%             | 17.8%         |
| New Retrained (epoch-30)     | Town06 | 0.931747 | 0.265974 | 87.2%                | 0.5%             | 4.0%          |

## 3. Geometry Analysis: Curves vs. Straights

| Model                        | Geometry/Direction   |   Samples |   DA IoU |   LL IoU | Center Success (%)   | Poor Lines (%)   |
|:-----------------------------|:---------------------|----------:|---------:|---------:|:---------------------|:-----------------|
| Baseline (retrained_v19.pth) | left                 |       539 | 0.935648 | 0.313179 | 72.5%                | 15.0%            |
| Baseline (retrained_v19.pth) | right                |       404 | 0.927186 | 0.313744 | 73.5%                | 20.3%            |
| Baseline (retrained_v19.pth) | straight             |       657 | 0.950888 | 0.2905   | 92.7%                | 4.1%             |
| New Retrained (epoch-30)     | left                 |       539 | 0.935648 | 0.279542 | 75.0%                | 18.4%            |
| New Retrained (epoch-30)     | right                |       404 | 0.927186 | 0.276513 | 74.8%                | 23.3%            |
| New Retrained (epoch-30)     | straight             |       657 | 0.950888 | 0.262038 | 92.8%                | 7.3%             |

## 4. Cross-Analysis: Curves vs. Straights per Town

### Lane Line IoU Comparison:
| Town   | Geometry   |   Baseline (retrained_v19.pth) |   New Retrained (epoch-30) |
|:-------|:-----------|-------------------------------:|---------------------------:|
| Town01 | left       |                       0.295166 |                   0.243272 |
| Town01 | right      |                       0.306136 |                   0.282284 |
| Town01 | straight   |                       0.316983 |                   0.273804 |
| Town02 | left       |                       0.351857 |                   0.305871 |
| Town02 | right      |                       0.276847 |                   0.227264 |
| Town02 | straight   |                       0.310286 |                   0.25825  |
| Town04 | left       |                       0.322169 |                   0.30555  |
| Town04 | right      |                       0.3697   |                   0.344096 |
| Town04 | straight   |                       0.273321 |                   0.250111 |
| Town06 | left       |                       0.28977  |                   0.274039 |
| Town06 | right      |                       0.345002 |                   0.328491 |
| Town06 | straight   |                       0.275243 |                   0.260868 |

### Post-processed Center Line Success Comparison:
| Town   | Geometry   | Baseline (retrained_v19.pth)   | New Retrained (epoch-30)   |
|:-------|:-----------|:-------------------------------|:---------------------------|
| Town01 | left       | 73.2%                          | 73.2%                      |
| Town01 | right      | 69.6%                          | 69.6%                      |
| Town01 | straight   | 95.5%                          | 94.3%                      |
| Town02 | left       | 66.7%                          | 67.5%                      |
| Town02 | right      | 67.0%                          | 67.5%                      |
| Town02 | straight   | 81.9%                          | 81.9%                      |
| Town04 | left       | 81.1%                          | 84.6%                      |
| Town04 | right      | 83.2%                          | 86.1%                      |
| Town04 | straight   | 97.5%                          | 98.3%                      |
| Town06 | left       | 66.7%                          | 72.8%                      |
| Town06 | right      | 100.0%                         | 100.0%                     |
| Town06 | straight   | 92.1%                          | 92.8%                      |

