# Literature Review & Engineering Synthesis: Hand-Drawn Electrical Circuit to Simulation (`ink2sim`)

> **ขอบเขตเอกสาร:** สังเคราะห์จากรายงานทบทวนวรรณกรรม 32 หน้า ([ทบทวนวรรณกรรมวงจรวาดมือสู่การจำลอง.pdf](literature-review-docs/ทบทวนวรรณกรรมวงจรวาดมือสู่การจำลอง.pdf), 2000–2026/2027) และตรวจสอบข้อเท็จจริงเชิงลึกจากเปเปอร์ฉบับเต็ม (Full-Text) ทั้ง **13 ฉบับ** ใน `research/full-text-paper/` เพื่อใช้เป็นฐานความรู้สำหรับออกแบบระบบ **`ink2sim`** (เป้าหมายเริ่มต้น: **RLC รองรับ DC/AC**, Self-Hosted บนเครื่องส่วนตัว RTX 4050 6 GB + `ngspice 45.2`, แยกบทบาท **IP vs. ML/DL/CV** ชัดเจน และพร้อมขยายสู่ระดับ Production)

---

## 1. ข้อค้นพบเชิงประจักษ์ 5 ประการ (Core Empirical Laws)

1. **Cascading Failure Gap — `mAP` สูงไม่ได้แปลว่าจำลองได้จริง**
   - งานวิจัยจำนวนมากทำ Component Detection `mAP@0.5` ได้ 94%–99% แต่เมื่อประเมินครบวงจรถึง Netlist/Simulation อัตราความสำเร็จลดลงเหลือ 80%–95% (เช่น Rachala 2021: 98.1% → 80.0%; PCBnet 2026: 94.54% → 84.47%; Peker 2026: Printed 93.33% → Hand-drawn 85.33% มี *Hand-Drawn Domain Gap* 8.0 pts)
   - ความผิดพลาดเล็กน้อยที่ต้นน้ำ (พลาด 1 อุปกรณ์, สลับ 1 ขั้ว, เชื่อมสายผิด 1 จุด, อ่านค่าหน่วยผิด 1 ตัว) ทำลายผลทางไฟฟ้าทั้งวงจร

2. **Topology & Connectivity Recovery คือจุดคอขวดอันดับ 1**
   - ทั้ง Wang et al. (2026) (41/64 ภาพที่พลาดเกิดจาก connectivity) และ Sketch2Sim (2026) (75% ของวงจรที่พลาดเกิดจาก topology) ชี้ตรงกันว่า **การแกะสายไฟ การแยกจุดตัดกับจุดเชื่อม (Crossover vs. Junction) และการผูกขั้วเข้ากับโหนด** คือจุดแตกหักหลัก
   - Ablation ของ Wang et al. (2026) พิสูจน์ว่าหากตัด **Explicit Crossover Straight-Through Pairing** ออก ความผิดพลาดพุ่งจาก 41 ภาพเป็น **947/1,317 ภาพ** ทันที

3. **Endpoint Semantics (ขั้วและทิศทาง) ด้วย Keypoint Heatmap ชนะ OBB และ Rule-Based ขาดลอย**
   - Horizontal Bounding Box บอกขั้วไม่ได้; Continuous Angle Regression บน CGHD (Bayer 2024) ได้เพียง **53.37%** (±5°); OBB แยก Mirror State (ซ้าย-ขวา) ของอุปกรณ์หลายขาไม่ได้
   - Ablation ของ Wang et al. (2026, Table 7, `N = 1,261`) พิสูจน์ชัด: Rule-based orientation mapping **81.76%** → Discrete orientation/mirror classifier **96.27%** → **Ordered Terminal Keypoint Heatmap (ViTPose-style) 99.37%** (ผิดเพียง 8 ภาพ) สอดคล้องกับการออกแบบชุดข้อมูล port heatmap ของ Digitize-HCD (2025)

4. **Pure Zero-Shot VLMs มีภาวะ Spatial Blindness — ต้องใช้ Hybrid CV + Deterministic/Verifier Architecture**
   - บน PCBnet (2026) โมเดล Frontier MLLM แบบ Zero-Shot (GPT-5.4, Claude Opus 4.6, Gemini 3 Pro, DeepSeek-V3.2, Qwen3.5-Plus) ทำ Component mAP ได้เพียง **27%–34%** และ Netlist Connectivity ร่วงเหลือ **7.02%–9.26%** เทียบกับ Hybrid CV **84.47%**
   - บน SPARC (2026) การปล่อยให้ LLM คำนวณกฎวงจรเองได้แค่ ~43%–57% (และ SymPy code-gen ร่วงเหลือ 2%–45%) แต่เมื่อส่งเข้า `ngspice` พุ่งเป็น **83.1%**; ขณะเดียวกันเมื่อเปลี่ยนจาก Gold Netlist เป็น Auto-extracted Netlist คะแนนร่วงทันที **-17.8 ถึง -30.7 pts** ยืนยันว่า Vision-to-Netlist คือคอขวดหลัก

5. **Validation กับ Simulation จับ Error คนละชนิดกัน (Non-Nested) และ `ngspice` มี Silent Failures**
   - CIR (2026, `arXiv:2609.26830`) พิสูจน์บน 150 วงจรว่า:
     - **10.7% (16/150)** ผ่าน `ngspice` แบบเงียบๆ (ไม่มี Error/Warning) ทั้งที่ผิดโครงสร้าง (12 วงจรมี **Dangling Pin**) — ทดสอบบนวงจรแบ่งแรงดัน 5 V ที่ขา R2 ลอย `ngspice` คืน **5.00 V แทน 2.50 V** โดยไม่แจ้งเตือน
     - **4.7% (7/150)** ผ่านตัวตรวจดีกรีโหนด (ทุกโหนด degree ≥ 2) แต่ล้มใน `ngspice` ด้วย `singular matrix` เพราะโหนดอยู่ระหว่างตัวเก็บประจุ 2 ตัว (เปิดวงจรที่ DC — *DC-Path Blind Spot*)
   - บทสรุปสำหรับ Production: ต้องมี **Typed IR + Static Physics Validator (ตรวจทั้ง Dangling Pin และ DC-Path) + Ngspice CLI + Visual Echo (Human-in-the-Loop)** ควบคู่กันเสมอ

---

## 2. แผนผังบทบาท IP vs. ML / DL / CV (สำหรับรายวิชา IPPR & ML)

ตารางนี้แยกบทบาทของแต่ละศาสตร์อย่างชัดเจนเพื่อใช้ทั้งในการออกแบบสถาปัตยกรรม การทำ Ablation Study และการนำเสนอรายวิชา:

| ขั้นตอนในไปป์ไลน์ | Classical Image Processing (IP) | Pattern Recognition / Graph / Classic ML | Deep Learning & Computer Vision (DL / CV) | บทเรียนจากวรรณกรรม |
| :--- | :--- | :--- | :--- | :--- |
| **1. Preprocessing & Wire Extraction** | Denoising (NLM/Gaussian), CLAHE, Adaptive Thresholding, Deskew/Perspective, Morphological Opening/Closing, Skeletonization (Zhang-Suen) | Connected-Component Labeling (CCL), Contour Filtering, Line-Hit Ratio | **U-Net Tiled Binary Stroke / Wire Segmentation** (Bayer 2024: 98.16% pixel acc; PCBnet 2026: 93.70% Wire IoU) | IP ล้วนพังเมื่อเจอเส้นตารางกระดาษ/เงา/เส้นจาง; U-Net ฟื้นเส้นจางและลบพื้นหลังได้ แต่ IP (Morphology + Skeleton + CCL) ยังจำเป็นในการแปลง mask เป็นโครงสร้างเส้น 1px |
| **2. Component & Auxiliary Detection** | *(Baseline เปรียบเทียบ)* Morphological shape grouping, HOG + Linear SVM (Lakshman Naika 2018: 96.9% เฉพาะภาพตัดเดี่ยว) | NMS / Bounding-Box Geometry, Aspect-Ratio & Size Priors | **YOLO Family** (YOLOv8/v10/v11/YOLO26 NMS-free + STAL สำหรับวัตถุเล็ก) ตรวจจับ Component + Text + Junction + Crossover | DL ชนะขาดเรื่องความทนทานต่อลายมือ/แสงเงา/สเกล; YOLO26 เพิ่ม STAL ลดปัญหาวัตถุเล็กหายและไม่มี DFL/NMS จึง export ONNX ได้เสถียร |
| **3. Port / Polarity Localization** | Boundary-Wire Intersection Scan (Edge-Scan: SINA พบว่าได้ F1 แค่ 43.6%) | Skeleton Endpoint Clustering (SINA Skeleton-OCR: F1 95.3%), Template Angle Heuristics (Wang: 81.76%) | **2D Gaussian Port Heatmap / Keypoint Pose Head** (Digitize-HCD 2025; Wang 2026 ViTPose-style: **99.37%**) | สำหรับ RLC: R/L/C ไม่ขึ้นกับขั้ว (Symmetric 2-port) แต่ Vdc/Idc/Vac และอุปกรณ์ Active ในอนาคตต้องการ **Ordered Port Heatmaps** เพื่อรู้ขั้ว +/- และลำดับขา |
| **4. Topology & Crossing Disambiguation** | Component Suppression (Masking/Inpainting), Light Morphological Gap Repair, Point-to-Wire Snapping | **DBSCAN** รวม keypoints, **Wire CC-Guided Graph Selection**, **180° Crossover Straight-Through Pairing** (Wang 2026) หรือ **Two-Pass Crossing Disambiguation** (SINA 2026) | HAWP Candidate Keypoints (Wang 2026), Crossover/Junction Object Class, *(อนาคต)* GNN Edge Scorer | Classical Graph + Wire CC + Explicit Crossover Pairing ให้ความแม่นยำ 96.89% (Terminal-Pair F1 99.70%) และอธิบายได้ 100% |
| **5. Handwritten Engineering OCR** | Deskew, Contrast Normalization, 0°/90° Orientation Test | Regex / Engineering Unit Grammar (`k, M, m, u/µ, n, p, Ω, F, H, V, A, Hz`), Confusion Rules (`O/0`, `l/1/I`, `u/µ`) | **Decoupled Text Detector + Sequence OCR** (PARSeq หรือ CRNN-CTC 68 engineering chars; Sketch2Sim CER 6.47%, PCBnet YOLO+PaddleOCR CER 6.33%) | รัน OCR ทั้งภาพล้มเหลวทุกเอนจิน (CER > 21%); ต้องตัดกรอบข้อความก่อนเสมอ (PCBnet Table II) |
| **6. Text-Component Association** | Spatial Geometry & Alignment Features | **Scale-Aware Nearest Matching** (Wang 2026) + **Hungarian Optimal Assignment** + **PCBnet 3 Constraints** (Category Consistency, H/V Alignment, Local Uniqueness) | *(ทางเลือกเสริม)* Confidence-Guided Local VLM Gatekeeper เฉพาะกรอบที่ confidence ต่ำ | กฎ Category Consistency (`Ω`↔R, `F`↔C, `H`↔L, `V`↔Vsrc, `Hz`↔AC) ลด OCR/Association Error ได้อย่างมากโดยไม่เสียต้นทุน GPU/API |
| **7. Typed IR, ERC & Simulation** | — | **Typed IR (CIR)**, Static Graph ERC (Ground, Dangling Pin, Shorted Source, **DC-Path Reachability**), Bipartite Graph Isomorphism Verification | **Physics Engine (`ngspice 45.2` CLI)** รัน `.op` / `.ac` / `.tran` + Binary `.raw` Parser | แยกงานคำนวณฟิสิกส์ให้ `ngspice` 100% และใช้ Static ERC ปิด Silent Failure 10.7% และ Singular Matrix 4.7% |

---

## 3. วิวัฒนาการ 4 ยุคของงานวิจัย (2000–2026/2027)

| ยุค | ช่วงปี | แนวทางหลัก | จุดเด่น | ข้อจำกัดหลัก |
| :--- | :--- | :--- | :--- | :--- |
| **ยุคที่ 1: Classical IP & Handcrafted Features** | 2000–2019 | Thresholding, Thinning, Morphology, HOG + SVM / ANN / FSM (Edwards & Chandran 2000; Moetesum 2018; Lakshman Naika 2018) | เบา อธิบายได้ 100% | เปราะบางต่อแสงเงา กระดาษมีเส้น รอยยับ และมักต้องตัดสัญลักษณ์แยกเดี่ยวไว้ล่วงหน้า |
| **ยุคที่ 2: Deep Object Detection + Modular Graph → SPICE** | 2020–2026 | YOLO + Wire Extraction (Hough/Skeleton/CCL/HAWP) + OCR + Keypoint/Heatmap → SPICE (Rachala 2021; Bayer 2024; Bohara 2024; Peker 2026; Wang 2026; Sketch2Sim 2026) | ทนทานต่อลายมือ รัน Self-Hosted ได้เร็ว ความแม่นยำครบวงจรแตะ **85%–95.14%** | เสี่ยง Cascading Failures หากขาดตัวแยก Crossover, Endpoint Semantics หรือ Static ERC |
| **ยุคที่ 3: IC/PCB Transfer & Graph Neural Networks** | 2023–2026 | U-Net Wire Mask, GAT/Transformer Link Prediction, Multi-type Junction Classifier (AMSNet 1/2, Image2Net, Netlistify, Hu 2024, Fuchs 2025) | รับมือวงจรหนาแน่นสูงและแยก Crossing/Mirror ได้ดีมาก | ส่วนใหญ่ฝึกบนภาพพิมพ์ IC/PCB ต้องปรับโดเมนเมื่อนำมาใช้กับภาพถ่ายวาดมือ |
| **ยุคที่ 4: Hybrid CV+VLM, Agentic AI & Physics-Verified RL** | 2024–2026/27 | Hybrid CV + Visual Prompting/Multi-Agent + Simulator-in-the-Loop + Physics Verifier (NSC, SINA, PCBnet, SPARC, AutoVSR, CIR, CircuitPile, Circuit-MLLM, CIRCUIT-R1) | ปิดช่องโหว่ความหมาย (OCR/Pairing/Analysis Selection) และตรวจสอบด้วยกฎฟิสิกส์จริง | ระบบที่ใช้ Frontier VLM/Multi-Agent มี latency สูงและพึ่ง API (ยกเว้นโมเดลเฉพาะทางขนาดเล็กอย่าง 4B–8B หรือ Hybrid CV-first) |

---

## 4. สรุปเจาะลึกเปเปอร์ฉบับเต็มทั้ง 13 ฉบับ (Verified Local Full-Text Index)

### กลุ่ม A: Hand-Drawn End-to-End Pipelines (แกนหลักของ `ink2sim`)

| เปเปอร์ (ไฟล์ใน `research/full-text-paper/`) | โดเมน & ชุดข้อมูล | สถาปัตยกรรมหลัก | ผลลัพธ์เชิงปริมาณที่ยืนยันแล้ว | ข้อจำกัด / ข้อควรระวัง | สิ่งที่ `ink2sim` ควรหยิบมาใช้ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Wang et al. (May 2026, *MDPI Sensors*)** [`Wang et al. (2026, MDPI Sensors).pdf`](full-text-paper/Wang%20et%20al.%20(2026,%20MDPI%20Sensors).pdf) | ภาพถ่ายกล้องจริงวงจรวาดมือทั่วไป; ฝึก CGHD + Digitize-HCD + custom (4,548 ภาพ, 57 คลาส); ทดสอบอิสระ **1,317 ภาพ** (71.45% มี crossover, 95.75% มีขั้วทิศทาง) | 10 ขั้นตอน: Resize 1024 → **YOLOv10** → **PARSeq OCR** + Scale-Aware Assoc → **HAWP keypoints** + DBSCAN → Wire Enhancement + **Wire CC-Guided Reasoning** (snapping + 180° crossover pairing + sparse within-CC + inter-CC bridge) → **DINOv2 + ViTPose-style Endpoint Semantics** → `ngspice 45.2` | **Strict End-to-End: 95.14%** (1253/1317); Comp 98.86%; Conn 96.89% (**Terminal-Pair F1 99.70%**, edit 0.12/img); OCR+Assoc 98.25%; **Endpoint Sem 99.37%**; CGHD drafter split (21–22): 0.537 mAP@0.5 / 0.348 mAP@0.5:0.95; Runtime **2.93s** (RTX 4090D); Public GitHub + HF weights | Error ที่เหลือ (41 ภาพ): **เส้นจาง 53.66%**, keypoints เบียด 41.46%, ลบอุปกรณ์ไม่หมด 31.71%; 513/1273 ขาด `.lib` ตอนแรก (แก้ได้ 497); Benchmark 1,317 ภาพยังรอเปิดสาธารณะ | **แกนหลักอันดับ 1:** Point-First Wire CC Reasoning + 180° Crossover Pairing + Scale-Aware OCR Assoc + Ordered Port Heatmap + 4-stage SPICE funnel + Terminal-Pair F1 metric |
| **Sketch2Sim (Kawsar et al., Oct 2026, *PeerJ CS*)** [`Sketch2Sim (Kawsar et al., 2026, PeerJ CS).pdf`](full-text-paper/Sketch2Sim%20(Kawsar%20et%20al.,%202026,%20PeerJ%20CS).pdf) | **1st-order RLC** วาดมือ 1,000 ภาพ (`Circuit1K`, 6 คลาส: R, L, C, Vdc, Vac, Idc; 6,978 instances; 3,000 text boxes; 68 engineering chars); split 70/20/10 | Preprocess (272×272) → Dual **YOLOv8-small** (Comp + Text) → **CRNN-CTC** (1.08M params) → Mask + Canny + Skeleton + **DBSCAN** → 4-side midpoint nearest-neighbor → DC MNA Solver + Flask Web UI | YOLOv8s Comp `mAP@0.5 = 0.987` (Table 7; Table 17 ระบุ 98.9%), `mAP@0.5:0.95 = 0.697`; CRNN **CER = 6.47%**; End-to-End **94%** (47/50, 95% CI 83.5–98.1%); Runtime **1.96s** | **Stress-test 12 ภาพยาก รอดแค่ 1/12!**; ย่อเหลือ 272×272; **ไม่แก้ Crossover**; hardcode โหนดล่างสุดเป็น GND; ไม่มีขั้ว +/-; MNA แก้ได้แค่ DC (ชอร์ต L, เปิด C); ไม่ระบุ drafter-disjoint; Table 14 ตัวหาร 4 vs 3 failed images คลาดเคลื่อนเล็กน้อย | ชุดข้อมูลเปิด `Circuit1K` + 68-char OCR บน Kaggle/Zenodo; แนวคิด **Human-in-the-Loop Web UI** (แสดง annotated overlay + editable netlist ก่อนจำลอง) |
| **Bayer et al. (Feb 2024, *arXiv*)** [`Bayer et al. (2024, arXiv).pdf`](full-text-paper/Bayer%20et%20al.%20(2024,%20arXiv).pdf) | **CGHD** ภาพถ่ายสมาร์ตโฟนจริง (2,424 ภาพ, 59 คลาส, กระดาษมีเส้น/กราฟ/ไวท์บอร์ด); **Drafter-Disjoint split** (1–20,25 train / 21–22 val / 23–24 test) | Faster R-CNN (ResNet-152) + **U-Net 256×256 Multi-Origin Tiled Binary Stroke Seg** + Template-Assisted CNN-MLP Orientation (1°) + CNN+BiLSTM OCR (97 chars) + Blob Edge Extraction | **U-Net Pixel Acc = 98.16%**; Faster R-CNN mAP = **18%**; Orientation ±5° = **53.37%** (vs 46.42% no template); OCR **CER = 83.27%** | ไม่มีตัวเลขประเมิน graph extraction เชิงปริมาณ (โชว์ตัวอย่าง 1 ภาพ) | **U-Net Tiled Binary Stroke Segmentation** เพื่อลบเส้นกราฟกระดาษ/เงาและฟื้นเส้นสายไฟจาง + กฎ **Drafter-Disjoint Split** |
| **Peker et al. (Jan 2026, *IEEE Access*)** [`Peker et al. (2026, IEEE Access).pdf`](full-text-paper/Peker%20et%20al.%20(2026,%20IEEE%20Access).pdf) | วงจร **MOSFET Analog** 354 ภาพ (7 topologies, 15× aug) + ทดสอบ **300 ภาพจาก 3 unseen topologies** (150 printed + 150 hand-drawn) | NLM Denoise + CLAHE + Adaptive Thresh + Morph + Skeleton → 4 YOLO L/X models (MOSFET det, G/D/S/Body seg, V-bias seg, GND det) → Contour Node Detection → **Zero-Tolerance LTspice `.raw` Node-Voltage Validation** | **Printed 93.33% vs. Hand-Drawn 85.33%** (-8.0 pts); MOSFET det 2,199/2,200; GND 600/600; Contour Node 100% (ไม่มี crossover); Runtime **12.7s** (RTX 1650 Ti) | เฉพาะ MOSFET เท่านั้น; **ไม่มี OCR**; **ไม่รองรับ Wire Crossover**; ประสิทธิภาพตกเมื่อมี >20 MOSFETs ที่ 640×640 เพราะ bbox คลาดเคลื่อนทำ crop terminal seg พลาด | **Automated Binary `.raw` Functional Verification** (เทียบค่าแรงดัน/กระแสกับ Ground Truth แบบ topology-aware แทนการเช็กแค่ netlist syntax) |
| **Bohara & Krishnamoorthy (2024, *IEEE Access*)** [`Deep_Learning-based_Framework_for_Power_Converter_.pdf`](full-text-paper/Deep_Learning-based_Framework_for_Power_Converter_.pdf) | Power Converters (CGHD v6 14 คลาส + 176 ภาพ + 432 null); ทดสอบ **140 ภาพ** Buck/Boost/Buck-Boost (CCM/DCM) | YOLOv8m + EasyOCR/Tesseract + Shi-Tomasi Corners + **MLSD** + K-means (Kirchhoff) + Graph Traversal + Hardcoded Converter ID → PySpice | YOLOv8m `mAP@0.5 = 96.7%`; Netlist Accuracy **95.71%** (134/140); Ablation: **Shi-Tomasi+MLSD 95.71%** vs Harris+Hough 47.86%; Runtime 8.87s | เฉพาะทางสูงมาก มี Algorithm 3 hardcode แยกชนิด converter; ใช้ Euclidean distance ตรงๆ; K-means ต้องรู้จำนวนโหนดล่วงหน้า; ไม่รายงาน accuracy ราย stage | บทเรียนเรื่อง MLSD ดีกว่า Hough และแนวคิดส่งออก Graph + Adjacency Matrix |
| **Rachala & Panicker (2021, *arXiv* / 2022 *SN CS*)** [`Rachala & Panicker (2021, arXiv).pdf`](full-text-paper/Rachala%20&%20Panicker%20(2021,%20arXiv).pdf) | ภาพสแกน 154 ภาพจากผู้วาด 5 คน (51 test), 5 คลาสพื้นฐาน (V, R, C, L, D) | YOLOv5 (วางก่อน Adaptive Thresholding) + Hough Lines (H/V) + Line Intersections + Contour + K-means (`k = 2*N`) | YOLOv5 `mAP@0.5 = 98.1%` (Table 1; 98.2% ใน Abstract; Inductor AP 90.93%); Node 47/51; Rebuild **80% (41/51)** ใน **0.33s** | จำกัด **1 อุปกรณ์ต่อกิ่ง**; ไม่มี OCR, ขั้ว, หรือ crossover; พลาด 1 ตัวพังทั้งวงจร | หลักการวาง **Object Detection บนภาพดิบก่อน Binarization** เพื่อไม่ให้เสียข้อมูลสี/ความเข้ม |

### กลุ่ม B: Dataset, Detector, Hybrid Topology, OCR & Verification (7 ฉบับเสริมสำคัญ)

| เปเปอร์ (ไฟล์ใน `research/full-text-paper/`) | จุดเน้นหลัก | ผลลัพธ์ / กลไกสำคัญที่ยืนยันแล้ว | นัยสำคัญต่อ `ink2sim` |
| :--- | :--- | :--- | :--- |
| **Digitize-HCD (Ahmed et al., 2025, *Data in Brief*)** [`1-s2.0-S2352340925000472-main.pdf`](full-text-paper/1-s2.0-S2352340925000472-main.pdf) | ชุดข้อมูลวาดมือ 1,277 ภาพสแกน 600 dpi จาก **176 ผู้วาด** (A4 ขาว, ปากกา/ดินสอ) | 17 คลาส (**16 อุปกรณ์ + 1 `wire crossover`**, 18,602 AABBs); **11,936 polygon text labels** (44,443 chars, มี `Ω` และ `µ`); **Port Localization Dataset (`320×320`, crop `1.1×max(w,h)`)** เป็น **2D Gaussian Heatmaps** (1 heatmap สำหรับ R/L/C/AC; แยก channel ต่อขั้วสำหรับ DC/Diode/BJT/MOSFET; **2 heatmaps สำหรับ crossover**) | แหล่งฝึกหลักสำหรับ **Detector + Engineering OCR + Port Heatmaps** (ต้องเติม Document Degradation เพราะต้นฉบับเป็นภาพสแกนสะอาด ไม่มีเงา/มุมกล้อง) |
| **CIR (Pirouzan, Sep 2026, *arXiv:2609.26830*)** [`2609.26830v1.pdf`](full-text-paper/2609.26830v1.pdf) | โปรโตคอลประเมิน 4 ระดับ (Schema, Topology, Executable, Component-Set) บน 150 วงจร | พิสูจน์ 4 ระดับ **ไม่ซ้อนทับกัน**: **10.7% Silent Failure** (Dangling Pin รัน ngspice ผ่านแต่ได้ 5.00 V แทน 2.50 V) + **4.7% DC Convergence Failure** (โหนดคั่นกลางตัวเก็บประจุผ่าน degree≥2 แต่เกิด `singular matrix`); Closure Invariant ห้าม emit `.subckt` ที่ไม่นิยาม (กัน 23/79 baseline failures); **PySpice ก่อ error เพิ่ม 9 node-name + 14 opaque errors** | ออกแบบ **Typed IR (Central Pin Registry)** + **Refusal > Silent Substitution** + **Static ERC ที่มี DC-Path Reachability Check** + เรียก **`ngspice` CLI โดยตรง** (ไม่ใช้ PySpice) + ใช้โค้ดชุดเดียวกันระหว่าง eval harness กับ production |
| **SINA (Aldowaish et al., Jul 2026, *IEEE TCAD / arXiv:2607.01609* & short `2601.22114`)** [`2607.01609v1.pdf`](full-text-paper/2607.01609v1.pdf), [`2601.22114v1.pdf`](full-text-paper/2601.22114v1.pdf) | Hybrid Pipeline (YOLOv11 + CCL + Crossing Disambiguation + OCR + GPT-4o `T=0`) สำหรับ IC & PCB | **Overall 96.67%** (2.72× Masala-CHAI); Crossing Detection **Precision 100% / Recall 87%**; **Two-Pass Crossing Disambiguation** ด้วย virtual bridge components; **Skeleton-OCR Pin ID: F1 95.3%** (vs Edge-Scan 43.6%); 40-circuit Functional Validation: **Run 97.5% → Topological Match 92.5% → Exact 5% Match 90.0%**; ประเมินด้วย **Bipartite Graph Isomorphism** | ใช้ **CCL** สำหรับสายไฟโค้งงอ + เทียบ **Two-Pass Disambiguation** กับ 180° Pairing ของ Wang + ใช้ **Bipartite Graph Isomorphism** และเกณฑ์ **5% Functional Tolerance** ในชุดประเมินผล |
| **PCBnet (Huang et al., Aug 2026, *arXiv:2608.27923*)** [`2608.27923v1.pdf`](full-text-paper/2608.27923v1.pdf) | >300 PCB schematics (>50K comp, 150K wires, 100K text) + 3-Stage Pipeline (YOLOv11 + U-Net + PaddleOCR + Multi-Agent RAG/VLM) | Comp mAP **94.54%**, **Wire IoU 93.70%**, Conn **84.47%** (vs Zero-Shot MLLMs 7.02%–9.26%); **OCR Ablation:** Full-image 21.35% → YOLO+0°/90° Crop **6.33%** → +Domain Confusion Rules **4.07%** → +Visual Re-check **2.52%** → +**Component-Aware Pairing 1.43%** (ACC 98.57%) | **สูตร OCR + Pairing ระดับ Production:** แยกตัวตรวจจับกรอบข้อความ + ทดสอบหมุน 0°/90° + **3 Constraints** (*Category Consistency*, *H/V Geometric Alignment*, *Local Uniqueness*) + Confidence Gatekeeper |
| **YOLO26 Analysis (Chakrabarty, Jan 2026, *arXiv:2601.12882*)** [`2601.12882v1.pdf`](full-text-paper/2601.12882v1.pdf) | บทวิเคราะห์เชิงสถาปัตยกรรมของ Ultralytics YOLO26 (NMS-Free, DFL-Free, MuSGD, STAL, ProgLoss) | Native **1-to-1 NMS-Free** (deterministic latency, +43% CPU speedup); **DFL-Free Direct Regression** ปิด "Export Gap" สำหรับ ONNX/Edge; **STAL** ผ่อนเกณฑ์ IoU สำหรับวัตถุเล็ก (<1% area); รองรับ Det/Seg/Pose (RLE+OKS)/OBB | ตัวเลือก Detector/Pose ที่เหมาะมากกับสัญลักษณ์วงจรขนาดเล็กและ ONNX export บน RTX 4050 *(หมายเหตุ: เป็น secondary analytical review และต้องตรวจ license AGPL-3.0 ของ Ultralytics vs Apache-2.0 เช่น RT-DETR/custom head)* |
| **SPARC (Sadia et al., Jun 2026, *arXiv:2606.20643*)** [`2606.20643v1.pdf`](full-text-paper/2606.20643v1.pdf) | Multi-Agent Circuit QA (Planner + Circuit/Analysis/Output Spec + Error Diagnoser + `ngspice`) บน CktBench (1,205) & NetQ (495) | Accuracy **83.1% / 81.4%** (+25 ถึง +58 pts เหนือ CoT, +66 ถึง +76 pts เหนือ SymPy); Executability **>95%** (vs 0.07%–56% direct); ใช้ Auto-extracted Netlist คะแนนตก **-17.8 / -30.7 pts**; **16.2% ของ error มาจาก iterative LLM repair เขียนทับของเดิมที่ถูกอยู่แล้ว** | แยก SPICE generation เป็น 3 ส่วนอิสระ (**Circuit Spec / Analysis Spec / Output Spec**) และหลีกเลี่ยง multi-turn LLM patching แบบไม่มี guard เพราะก่อ regression ได้ง่าย |

---

## 5. ภูมิทัศน์ชุดข้อมูลสาธารณะและระเบียบวิธีฝึก (Dataset & Training Strategy)

| ชุดข้อมูล | ลักษณะภาพ | ขนาด & ผู้วาด | คลาส & ป้ายกำกับเด่น | เหมาะกับโมดูลใดใน `ink2sim` v1 (RLC) | ใบอนุญาต / แหล่งที่มา |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CGHD v15 / v16** (DFKI) | ภาพถ่ายสมาร์ตโฟนจริง (กระดาษขาว/มีเส้น/กราฟ/ไวท์บอร์ด/ข้อสอบ) | 3,269+ ภาพ (31+ ผู้วาด) | 59 คลาส, 248K+ BBs, มุม 1°, 85K+ texts, **320+ Binary Stroke Seg Maps**, Polygons | **Detector (domain robustness)** + **U-Net Stroke Segmentation** + **Drafter-Disjoint Eval** | CC BY 4.0 (Zenodo / GitHub DFKI) |
| **Digitize-HCD** (IUT, 2025) | ภาพสแกน 600 dpi (A4 ขาว, ปากกา/ดินสอ) | 1,277 ภาพ (**176 ผู้วาด**) | 17 คลาส (รวม `crossover`), 18.6K BBs, **11.9K Polygon OCR (`Ω`, `µ`)**, **320×320 Port Heatmaps** | **Detector** + **Engineering OCR** + **Ordered Port/Crossover Heatmaps** | CC BY 4.0 (Mendeley Data) |
| **Sketch2Sim / Circuit1K** (2026) | ภาพวาดมือ 1st-order RLC | 1,000 ภาพ | 6 คลาส RLC (R, L, C, Vdc, Vac, Idc), 3,000 text crops (**68 engineering chars**), SPICE-like Netlist | **RLC Detector + 68-char Engineering OCR + End-to-End RLC Benchmark** | CC BY 4.0 (Zenodo 19742065 / Kaggle) |
| **JUHCCR-v1** (2025) | สัญลักษณ์เดี่ยววาดมือ + augmented | 3,000+ ต้นฉบับ | 20 คลาส (150/คลาส) | Benchmark เปรียบเทียบ **Classical IP (HOG+SVM) vs CNN Classifier** | Public GitHub |
| **Synthetic Circuitikz + Degradation** | สร้างจาก Netlist จริง → เรนเดอร์หลายสไตล์ + Augraphy/รอยยับ/เงา/กราฟ | สร้างได้ไม่จำกัด (เช่น 10K–50K) | **Ground-Truth ครบ 100% ทุกชั้น** (BBox, Wire Mask, Port Coords, OCR, SPICE Netlist, DC/AC `.raw`) | ปิดช่องว่างเรื่องขาดคู่ `(Image, Ground-Truth SPICE + DC/AC Simulation)` และช่วยฝึก U-Net Wire Mask + Port Heatmaps | Self-generated (MIT/Apache) |

**กฎระเบียบวิธีข้อมูลที่ห้ามละเมิด:**
1. **Drafter-Disjoint / Template-Disjoint Split:** แยกผู้วาด (หรือวงจรต้นแบบ) ออกจากการฝึก/ตรวจสอบ/ทดสอบอย่างเด็ดขาด เพื่อป้องกันการจำลายมือแล้วได้คะแนนสูงเกินจริง
2. **Harmonize Symbol Standards:** รองรับทั้ง **IEEE/ANSI** (resistor ฟันปลา) และ **IEC/DIN** (resistor สี่เหลี่ยม) ให้อยู่ในคลาสเดียวกัน แต่แยกคลาสที่สับสนง่าย (`fuse` vs `resistor`, `capacitor` vs `dc_source`, `resistor` vs `inductor`) ด้วย hard-negative sampling
3. **Realistic Camera Augmentation สำหรับชุดสแกน (Digitize-HCD / Synthetic):** เติมแสงเงาไม่สม่ำเสมอ, เส้นตารางกระดาษ, paper crease, perspective warp, stroke thinning/fading เพื่อปิด *Hand-Drawn Camera Domain Gap*

---

## 6. เกณฑ์ประเมิน 5 ระดับของ `ink2sim` (5-Level Non-Nested Evaluation Protocol)

ต่อยอดจาก CIR (4 ระดับ) + SINA/Peker/Wang เพื่อไม่ให้หลงเชื่อตัวเลขใดตัวเลขหนึ่งเพียงอย่างเดียว:

| ระดับ | ชื่อระดับ | ตัวชี้วัดหลัก | จุดมุ่งหมาย |
| :--- | :--- | :--- | :--- |
| **Level 1** | **Visual Perception** | Comp `mAP@0.5` & `mAP@0.5:0.95`, Wire `IoU`, Port Keypoint `OKS` / `L2 px`, OCR `CER` / `WER` | วัดประสิทธิภาพโมดูล IP vs DL รายจุด (ใช้ทำ Ablation สำหรับรายวิชา) |
| **Level 2** | **Schema & Static Physics ERC** | Schema Valid Rate, Ground `'0'` Present, Zero Dangling Pins (`deg ≥ 2`), Zero Shorted V-Sources, **DC-Path-to-Ground Valid** | ดักจับ **Silent Failures (10.7%)** และ **Floating-Cap Singular Matrix (4.7%)** ก่อนส่งเข้าตัวจำลอง |
| **Level 3** | **Topological Graph Equivalence** | Bipartite Graph Isomorphism Exact Match, Terminal-Pair `P / R / F1`, Mean Connectivity Edit Count (`FP + FN`), Normalized `NED` | วัดความถูกต้องของโครงสร้างวงจรแบบไม่ขึ้นกับชื่อโหนดหรือลำดับบรรทัด |
| **Level 4** | **Simulator Executability** | `ngspice 45.2` CLI Convergence Rate แยกโหมด `.op` (DC) และ `.ac` (Frequency Sweep) | ยืนยันว่า Netlist คอมไพล์และลู่เข้าจริงโดยไม่ error |
| **Level 5** | **Functional Electrical Equivalence** | DC Node-Voltage & Branch-Current Error (≤1% / ≤5% rel tol) + AC Magnitude (dB) & Phase (°) Curve Error เทียบ Ground-Truth `.raw` | เกณฑ์ตัดสินสุดท้ายว่าผลจำลองใช้งานได้จริงทางวิศวกรรม |

---

## 7. ข้อผิดพลาดด้านบรรณานุกรมที่ตรวจพบใน PDF ต้นฉบับ (Editorial Errata)

บันทึกไว้เพื่อไม่ให้นำเลขผิดไปใช้อ้างอิงในรายงานรายวิชา:
1. ใน [ทบทวนวรรณกรรมวงจรวาดมือสู่การจำลอง.pdf](literature-review-docs/ทบทวนวรรณกรรมวงจรวาดมือสู่การจำลอง.pdf) หน้า 4 และ 8 อ้างอิง **Wang et al. (2026)** ด้วยเลข `2` (ซึ่ง Ref #2 คือ Edwards & Chandran 2000) — เลขที่ถูกต้องคือ **Ref #7** (ส่วนหน้า 11 และ 26 อ้างเป็น `45` ซึ่งคือ Hemker et al. 2024)
2. หน้า 10 และ 11 อ้างอิง **Chanam et al. (2026)** ด้วยเลข `44` (ซึ่งคือ Kelly & Cole 2024) — เลขที่ถูกต้องคือ **Ref #9**
3. ตารางหน้า 8–9 ยังขาดตัวเลขสรุปของ **Sketch2Sim** และรายละเอียดโค้ด/failure breakdown ของ **Wang et al.** — ข้อมูลครบถ้วนทั้งหมดถูกเติมไว้ในหัวข้อที่ 4 ของเอกสารนี้แล้ว
4. **Rachala & Panicker (2021)** อ้างอิงตัวเลข node recognition ของ Edwards & Chandran ผิดเป็น 92% (ต้นฉบับคือ 82%) และระบุ YOLOv5 mAP@0.5 ใน Abstract เป็น 98.2% แต่ใน Table 1 คือ 98.1%
5. **Sketch2Sim (2026)** มีความคลาดเคลื่อนเล็กน้อยในตัวเปเปอร์เอง: Table 7 รายงาน YOLOv8s `mAP@0.5 = 0.987` แต่ Table 17 & Conclusion เขียน `98.9%` และ Table 14 ใช้ตัวหาร 4 failed circuits ในคอลัมน์ `% of failed circuits` แม้เนื้อความระบุว่าผิด 3 จาก 50 ภาพ
