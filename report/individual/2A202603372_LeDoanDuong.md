# Báo cáo Day 22 · Nhánh Robot · Nhận thức 3D

Họ tên: Lê Đoàn Dương · MSSV: 2A202603372 · Ngày: 08/12/2026

Số liệu được lấy từ `src/robot/results.json` và các bảng CSV kết quả thí nghiệm.

## 1. Depth và median scaling

| predictor `noisy` | AbsRel | RMSE (m) | δ1 | scale |
|---|---:|---:|---:|---:|
| none | 0.2000 | 1.1610 | 0.4993 | 1.0000 |
| median | 0.0419 | 0.2994 | 1.0000 | 1.2671 |

Sai số 3D sau căn chỉnh: `xyz_median_m` = **0.1503 m**, `xyz_p95_m` = **0.6909 m** (predictor `noisy`).

Giá trị p95 có nghĩa là 95% điểm có sai số 3D không vượt quá khoảng 0.6909 m; đây không phải sai số tối đa tuyệt đối. Median scaling nhân toàn bộ dự đoán với tỷ lệ giữa median depth ground truth và median depth dự đoán. Cách này loại bỏ sai lệch scale toàn cục để đánh giá hình dạng và cấu trúc tương đối của bản đồ độ sâu công bằng hơn.

Tuy nhiên, scale được tính bằng ground truth trong quá trình đánh giá. Khi robot chạy thật, ground truth không có sẵn để tính scale như vậy. Vì thế, kết quả sau median scaling không phản ánh trực tiếp độ chính xác metric của hệ thống triển khai. Robot cần một nguồn xác định scale độc lập, chẳng hạn stereo calibration, LiDAR hoặc cảm biến chiều sâu.

## 2. Mô hình tương đối và điểm thưa

| predictor `relative` | AbsRel | δ1 |
|---|---:|---:|
| none | 0.7454 | 0.0000 |
| median | 0.1222 | 0.9434 |
| lsq_depth | 0.0786 | 0.9241 |
| lsq_disparity | 0.0397 | 1.0000 |

`relative` biểu diễn đầu ra disparity tương đối, không phải depth metric trực tiếp. Quan hệ giữa disparity và depth là phi tuyến: \(Z = fB/d\). Vì vậy, fit tuyến tính trực tiếp trong không gian disparity phù hợp hơn so với fit tuyến tính trong không gian depth đối với predictor này. Kết quả `lsq_disparity` đạt AbsRel 0.0397, tốt hơn `lsq_depth` với AbsRel 0.0786.

Mô hình metric cần được xác định scale và offset phù hợp với hệ tọa độ thực. Có thể dùng các điểm LiDAR hoặc depth ground truth đã biết để ước lượng phép biến đổi, thay vì coi đầu ra tương đối là khoảng cách mét.

**2b.** Căn chỉnh chỉ bằng điểm LiDAR thưa (`sparse_align`, predictor `relative`):

| Căn bằng | % pixel | AbsRel | xyz_p95 (m) |
|---|---:|---:|---:|
| gt_dense | 90.9766 | 0.0397 | 0.6929 |
| sparse, mỗi 6 hàng | 7.5391 | 0.0397 | 0.6933 |
| sparse, mỗi 12 hàng | 3.7630 | 0.0398 | 0.6946 |
| sparse, mỗi 24 hàng | 1.8750 | 0.0399 | 0.6944 |

Trong thí nghiệm này, mật độ thấp nhất được thử là 1.875% pixel (mỗi 24 hàng), và kết quả vẫn gần với căn chỉnh dense: AbsRel chỉ tăng từ 0.0397 lên 0.0399. Vì vậy, trong dữ liệu synthetic hiện tại, mật độ này vẫn chấp nhận được.

Tuy nhiên, không thể khẳng định mật độ 1.875% luôn đủ cho dữ liệu thật. LiDAR thực tế có thể phân bố điểm không đều, bị che khuất, nhiễu hoặc thiếu điểm ở vùng quan trọng. Khi đó, số lượng và vị trí anchor có thể ảnh hưởng đáng kể đến phép fit scale và offset.

## 3. Ngưỡng mặt đường

Các giá trị dưới đây là trung bình trên ba cấu hình `eps` được thử ở mỗi threshold trong tập tuning seed 0–4.

| threshold | ground_recall | object_points_lost | low_obstacle_points_lost |
|---:|---:|---:|---:|
| 0.10 | 0.9665 | 0.0270 | 0.2286 |
| 0.15 | 0.9883 | 0.0505 | 0.4390 |
| 0.20 | 0.9957 | 0.0759 | 0.5866 |
| 0.30 | 0.9999 | 0.1291 | 0.9798 |

Khi tăng threshold, khả năng nhận diện điểm mặt đường tăng lên, nhưng thuật toán cũng có xu hướng loại bỏ nhiều điểm thuộc vật thể, đặc biệt là vật cản thấp. Threshold 0.30 gần như loại bỏ toàn bộ điểm vật cản thấp trong thí nghiệm tuning. Đây là rủi ro lớn đối với robot di động.

Đối với robot cần tránh vật thấp, tôi ưu tiên threshold 0.10 hoặc 0.15 hơn 0.30. Threshold thấp hơn giữ lại nhiều điểm vật cản, dù có thể làm sót một phần điểm mặt đường. Trong hệ thống an toàn, việc giữ lại vật cản để xử lý ở bước sau thường quan trọng hơn việc loại bỏ mặt đường thật triệt để.

## 4. DBSCAN và box

Trên 5 frame held-out (seed 5–9), cấu hình mặc định tạo trung bình **38.2 box/frame**, trong khi số box ground truth trung bình là **9.2 box/frame**. Điều này cho thấy hệ thống tạo nhiều false positive và có thể tách một vật thể thành nhiều cụm nhỏ.

Với cấu hình đã tuning `(threshold=0.3, eps=0.8)`, số box giảm còn **15.0 box/frame**, gần hơn với 9.2 box/frame ground truth. Precision tăng từ 0.1937 lên 0.4933, trong khi recall giữ ở 0.8043.

DBSCAN có thể tách một vật thể thành nhiều cụm khi `eps` quá nhỏ hoặc điểm bị thưa, nhiễu, đứt đoạn. Ngược lại, nếu `eps` quá lớn, các vật thể ở gần nhau có thể bị gộp thành một cụm. Vì mật độ điểm thường giảm khi khoảng cách đến cảm biến tăng, một giá trị `eps` cố định có thể không phù hợp cho toàn bộ vùng quan sát. Có thể cân nhắc điều chỉnh `eps` theo khoảng cách hoặc mật độ điểm.

## 5. Stereo và ảnh thật

| SGBM | numDisparities | blockSize | Độ phủ | AbsRel | xyz_p95 (m) |
|---|---:|---:|---:|---:|---:|
| seed 5–9, có kết cấu | 32 | 7 | 0.8935 | 0.0428 | 0.6708 |
| seed 5–9, không kết cấu | 32 | 7 | 0.7721 | 0.2884 | 4.7306 |

Cấu hình SGBM được chọn trên seed 0–4 là `numDisparities=32`, `blockSize=7`. Trên held-out có kết cấu, độ phủ đạt 0.8935, AbsRel 0.0428 và xyz p95 0.6708 m. Khi ảnh không có kết cấu, AbsRel tăng lên 0.2884 và xyz p95 tăng lên 4.7306 m. Stereo matching cần các đặc trưng hình ảnh đủ rõ để tìm điểm tương ứng giữa hai ảnh; vùng phẳng hoặc ít kết cấu khiến thuật toán khó xác định disparity chính xác.

| TUM RGB-D | 1% | 5% | 10% |
|---|---:|---:|---:|
| nearest: RMSE / xyz_p95 | 0.1455 / 0.1416 | 0.0917 / 0.0537 | 0.0718 / 0.0329 |
| linear: RMSE / xyz_p95 | 0.1268 / 0.2621 | 0.0811 / 0.1179 | 0.0639 / 0.0718 |

Thí nghiệm dùng TUM RGB-D freiburg1_xyz (CC BY 4.0), half resolution, 8 frame. Khi tăng mật độ điểm từ 1% lên 10%, RMSE giảm ở cả hai phương pháp nội suy.

Linear có RMSE thấp hơn nearest ở cả ba mức mật độ, nhưng xyz p95 lại cao hơn. RMSE phản ánh sai số bình phương trung bình nên nhạy với các sai số lớn theo cách khác với percentile. Nội suy linear làm bề mặt mượt hơn và có thể giảm sai số trung bình, nhưng tại biên độ sâu hoặc vùng có thay đổi đột ngột, phép nội suy có thể tạo ra giá trị không đại diện cho bề mặt thật. Những sai số ở vùng này có thể làm p95 tăng.

Với robot, không nên chỉ dựa vào RMSE. Cần quan tâm thêm p95, độ phủ, sai số tại vùng nguy hiểm và độ ổn định theo thời gian. Đặc biệt, vùng có vật cản gần robot cần được đánh giá riêng vì một số ít sai số lớn cũng có thể ảnh hưởng đến quyết định tránh vật cản.

## 6. Đề xuất và rủi ro

| Thiết lập | threshold | eps | P | R | F1 | low lost |
|---|---:|---:|---:|---:|---:|---:|
| Mặc định, seed 5–9 | 0.15 | 0.6 | 0.1937 | 0.8043 | 0.3122 | 0.4547 |
| Chọn trên seed 0–4, báo trên seed 5–9 | 0.30 | 0.8 | 0.4933 | 0.8043 | 0.6116 | 0.9237 |

Cấu hình `(0.30, 0.80)` cải thiện precision và F1 rõ rệt trên held-out, đồng thời giảm số box dư thừa. Tuy nhiên, tỷ lệ mất điểm vật cản thấp lên tới 92.37%, so với 45.47% ở cấu hình mặc định. Vì vậy, đây không phải lựa chọn an toàn nếu chỉ sử dụng kết quả ground removal để quyết định đường đi.

Đối với robot thực tế, tôi không chọn cấu hình chỉ dựa trên F1. Tôi ưu tiên giữ lại vật cản thấp, sau đó xử lý false positive bằng các bước lọc và tracking tiếp theo. Có thể bắt đầu thử nghiệm với threshold thấp hơn, kết hợp điều chỉnh `eps` theo khoảng cách, rồi đánh giá riêng recall của vật cản thấp và tỷ lệ bỏ sót vật thể.

Rủi ro lớn khi chuyển từ dữ liệu synthetic sang dữ liệu thật là sự khác biệt về phân bố điểm, nhiễu cảm biến, điều kiện ánh sáng, bề mặt phản xạ và vật cản bị che khuất. Các tham số được tối ưu trên synthetic data có thể không tổng quát tốt. Trước khi triển khai, cần kiểm tra trên dữ liệu thu thập từ cảm biến thực và có cơ chế an toàn độc lập để phát hiện vật cản.

## Bonus (nếu làm)

Đã thực hiện đánh giá bổ sung trên dữ liệu TUM RGB-D thực, gồm 8 frame ở half resolution, với ba mật độ điểm thưa (1%, 5%, 10%) và hai phương pháp nội suy (nearest, linear). Kết quả được trình bày tại Mục 5.

## Dùng AI

Tôi sử dụng AI để hỗ trợ đọc hiểu yêu cầu lab, rà soát và giải thích các thuật toán, phân tích kết quả thực nghiệm, kiểm tra các trade-off và hỗ trợ diễn đạt báo cáo. Việc triển khai, chạy kiểm thử và thu thập kết quả được thực hiện trên repository và môi trường lab của tôi; các số liệu trong báo cáo lấy từ `results.json` và các file CSV do pipeline tạo ra.