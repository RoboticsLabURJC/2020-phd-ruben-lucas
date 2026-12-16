# Ultimate Perception Network Benchmarking Report

This report provides an objective, multi-dimensional evaluation comparing the YOLOPv2 baseline and your newly retrained model.

## 1. Overall Key Performance Indicators (KPIs)

| Model                        |   Avg DA IoU |   Avg LL IoU | Center Success Rate (%)   | Failed Centers (%)   | Poor Lines (%)   | Good Lines (%)   | Poor DA (%)   | Good DA (%)   |
|:-----------------------------|-------------:|-------------:|:--------------------------|:---------------------|:-----------------|:-----------------|:--------------|:--------------|
| Baseline (retrained_v19.pth) |     0.939769 |     0.304009 | 50.19%                    | 49.81%               | 11.88%           | 88.50%           | 7.31%         | 92.69%        |
| New Retrained (epoch-30)     |     0.939769 |     0.294948 | 49.81%                    | 50.19%               | 13.44%           | 86.94%           | 7.31%         | 92.69%        |

## 2. Performance Breakdown by CARLA Town

| Model                        | Town   |   DA IoU |   LL IoU | Center Success (%)   | Poor Lines (%)   | Poor DA (%)   |
|:-----------------------------|:-------|---------:|---------:|:---------------------|:-----------------|:--------------|
| Baseline (retrained_v19.pth) | Town01 | 0.963907 | 0.306301 | 10.5%                | 15.8%            | 4.2%          |
| Baseline (retrained_v19.pth) | Town02 | 0.962997 | 0.305163 | 12.5%                | 25.2%            | 3.2%          |
| Baseline (retrained_v19.pth) | Town04 | 0.900427 | 0.323794 | 86.2%                | 6.0%             | 17.8%         |
| Baseline (retrained_v19.pth) | Town06 | 0.931747 | 0.280778 | 91.5%                | 0.5%             | 4.0%          |
| New Retrained (epoch-30)     | Town01 | 0.963907 | 0.288046 | 8.5%                 | 20.2%            | 4.2%          |
| New Retrained (epoch-30)     | Town02 | 0.962997 | 0.280578 | 12.2%                | 27.3%            | 3.2%          |
| New Retrained (epoch-30)     | Town04 | 0.900427 | 0.322637 | 87.0%                | 5.8%             | 17.8%         |
| New Retrained (epoch-30)     | Town06 | 0.931747 | 0.288531 | 91.5%                | 0.5%             | 4.0%          |

## 3. Geometry Analysis: Curves vs. Straights

| Model                        | Geometry/Direction   |   Samples |   DA IoU |   LL IoU | Center Success (%)   | Poor Lines (%)   |
|:-----------------------------|:---------------------|----------:|---------:|---------:|:---------------------|:-----------------|
| Baseline (retrained_v19.pth) | left                 |       539 | 0.935648 | 0.313179 | 45.3%                | 15.0%            |
| Baseline (retrained_v19.pth) | right                |       404 | 0.927186 | 0.313744 | 42.3%                | 20.3%            |
| Baseline (retrained_v19.pth) | straight             |       657 | 0.950888 | 0.2905   | 59.1%                | 4.1%             |
| New Retrained (epoch-30)     | left                 |       539 | 0.935648 | 0.302864 | 44.5%                | 16.9%            |
| New Retrained (epoch-30)     | right                |       404 | 0.927186 | 0.300253 | 41.8%                | 21.3%            |
| New Retrained (epoch-30)     | straight             |       657 | 0.950888 | 0.285191 | 59.1%                | 5.8%             |

## 4. Cross-Analysis: Curves vs. Straights per Town

### Lane Line IoU Comparison:
| Town   | Geometry   |   Baseline (retrained_v19.pth) |   New Retrained (epoch-30) |
|:-------|:-----------|-------------------------------:|---------------------------:|
| Town01 | left       |                       0.295166 |                   0.269311 |
| Town01 | right      |                       0.306136 |                   0.310222 |
| Town01 | straight   |                       0.316983 |                   0.298873 |
| Town02 | left       |                       0.351857 |                   0.332706 |
| Town02 | right      |                       0.276847 |                   0.250976 |
| Town02 | straight   |                       0.310286 |                   0.281381 |
| Town04 | left       |                       0.322169 |                   0.324414 |
| Town04 | right      |                       0.3697   |                   0.366214 |
| Town04 | straight   |                       0.273321 |                   0.27077  |
| Town06 | left       |                       0.28977  |                   0.295439 |
| Town06 | right      |                       0.345002 |                   0.351281 |
| Town06 | straight   |                       0.275243 |                   0.283892 |

### Post-processed Center Line Success Comparison:
| Town   | Geometry   | Baseline (retrained_v19.pth)   | New Retrained (epoch-30)   |
|:-------|:-----------|:-------------------------------|:---------------------------|
| Town01 | left       | 14.3%                          | 10.7%                      |
| Town01 | right      | 17.9%                          | 16.1%                      |
| Town01 | straight   | 4.5%                           | 4.0%                       |
| Town02 | left       | 11.4%                          | 11.4%                      |
| Town02 | right      | 14.8%                          | 14.3%                      |
| Town02 | straight   | 8.4%                           | 8.4%                       |
| Town04 | left       | 74.1%                          | 74.8%                      |
| Town04 | right      | 89.8%                          | 89.8%                      |
| Town04 | straight   | 96.7%                          | 98.3%                      |
| Town06 | left       | 88.6%                          | 89.5%                      |
| Town06 | right      | 100.0%                         | 100.0%                     |
| Town06 | straight   | 92.4%                          | 92.1%                      |

