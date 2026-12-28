# Wyoming Vietnamese

Giải pháp nhận diện giọng nói (**STT** - Speech-to-Text) và phát giọng đọc (**TTS** - Text-to-Speech) tiếng Việt hoạt động hoàn toàn **cục bộ (local)**, riêng tư và tự nhiên dành riêng cho trợ lý ảo **Home Assistant (Assist)** thông qua giao thức chuẩn [Wyoming Protocol](https://github.com/OHF-Voice/wyoming).

Toàn bộ quá trình xử lý âm thanh và suy luận AI (inference) đều diễn ra ngay trên phần cứng của bạn trong mạng nội bộ (LAN): **không phụ thuộc dịch vụ đám mây (cloud-free), không mất phí API định kỳ và không gửi dữ liệu ra bên ngoài**.

> [!NOTE]
> Hệ thống hoạt động hoàn toàn ngoại tuyến (**100% offline**) khi các mô hình AI và giọng đọc đã có sẵn trong volume lưu trữ. Container chỉ cần kết nối Internet khi các tài nguyên được chọn còn thiếu và hệ thống chỉ tự động tải về khi `OFFLINE: false` (mặc định). Nếu bạn đổi engine nhận diện (`STT_ENGINE`), engine giọng đọc (`TTS_ENGINE`) hoặc chọn giọng đọc (`TTS_VOICE`) chưa có sẵn trong volume, container sẽ tự động tải về trừ khi bạn bật chế độ ngoại tuyến (`OFFLINE: true`).

---

## Điểm nổi bật

- **Tất cả trong một (All-in-One: STT & TTS)**: Tích hợp đồng thời cả nhận diện giọng nói lẫn chuyển văn bản thành giọng đọc tiếng Việt trong duy nhất một container Docker, dùng chung một cổng mạng (`10300`), giúp tiết kiệm tài nguyên và tinh giản cấu hình trên Home Assistant.
- **Bảo mật và Riêng tư tuyệt đối (100% Local & Privacy)**: Mọi dữ liệu thu âm, câu lệnh điều khiển và phản hồi nhà thông minh của gia đình bạn đều được xử lý nội bộ, không bao giờ bị chuyển ra ngoài Internet.
- **Linh hoạt lựa chọn 2 engine STT chất lượng cao**:
  - **Engine Zipformer (`STT_ENGINE: zipformer` - Mặc định)**: Mô hình `hynt/Zipformer-30M-RNNT-6000h` (30M tham số). Siêu nhẹ, tốc độ nhận diện tức thì, độ trễ tối thiểu, tiêu thụ rất ít tài nguyên phần cứng, đặc biệt phù hợp cho Raspberry Pi 4, NAS hoặc các thiết bị cấu hình khiêm tốn.
  - **Engine Gipformer (`STT_ENGINE: gipformer`)**: Mô hình `g-group-ai-lab/gipformer1.5-68M-rnnt` (68M tham số). Đạt độ chính xác hàng đầu (SOTA), khả năng kháng ồn môi trường xuất sắc (tiếng TV, quạt gió, tạp âm sinh hoạt), nhận diện đàm thoại tự nhiên và chuẩn xác cả 3 phương ngữ Bắc - Trung - Nam, chạy rất mượt mà trên Raspberry Pi 5 và x86 Mini PC.
- **Linh hoạt lựa chọn 2 engine TTS thế hệ mới**:
  - **Engine NghiTTS (`TTS_ENGINE: nghitts` - Mặc định)**: Xây dựng trên kiến trúc VITS (22.05 kHz) chạy qua runtime C++ `sherpa-onnx` tối ưu cao. Tốc độ phản hồi gần như tức thì, tiêu thụ rất ít tài nguyên phần cứng, rất lý tưởng cho Raspberry Pi 4/5, NAS hoặc các dòng Mini PC tiết kiệm điện.
  - **Engine ZeroTTS (`TTS_ENGINE: zerotts`)**: Mô hình AI ngôn ngữ giọng nói ZeroTTS kết hợp MOSS Audio Codec 48 kHz qua runtime C++ GGML, hỗ trợ xử lý luồng song song (pipelined streaming). Hỗ trợ 2 kiến trúc mô hình cân bằng hoàn hảo: **Q8_0** (chất âm tối đa trên máy mạnh) và **Q4-Hybrid** (kiến trúc Mixed Precision tối ưu: giữ Q8_0 ở Attention, Embedding và Output Head nhằm bảo toàn chất âm tự nhiên, chỉ lượng tử hóa Q4_0 ở các lớp FFN lớn để giảm áp lực bộ nhớ đệm CPU và tăng tốc gần gấp đôi, bảo toàn chất lượng âm thanh). Hoạt động rất mượt trên CPU x86 có **AVX-512**, **AVX2** (Intel N100, Core i thế hệ 4 trở lên, AMD Ryzen...) hoặc ARM có tập lệnh tăng tốc DotProd (như Raspberry Pi 5); với các dòng máy x86 không có AVX2 (như Celeron N5105, J4125) hoặc thiết bị ARM thiếu DotProd (như Pi 4), mặc định hệ thống tự động nhận diện và cấu hình tối ưu (`ZEROTTS_QUALITY: "auto"`) cùng phiên bản MOSS Codec INT8 để tối ưu tốc độ phát tiệm cận thời gian thực mà vẫn giữ trọn vẹn chất âm tự nhiên.
- **Thư viện 28 giọng đọc phong phú**: Cung cấp sẵn 20 giọng NghiTTS và 8 giọng ZeroTTS với đầy đủ các vùng miền Bắc - Trung - Nam, giọng nam, giọng nữ, đa dạng phong cách từ trợ lý ảo, phát thanh viên, MC cho đến đọc truyện, tâm sự.
- **Xử lý ngắt nghỉ tự nhiên theo ngữ pháp**: Thuật toán tự động nhận diện cấu trúc câu (dấu chấm, phẩy, hai chấm...) và các đoạn văn để căn chỉnh khoảng lặng hợp lý, giúp câu thoại liền mạch, lưu loát, không bị dồn chữ hay cảm giác "đọc như máy".
- **Tự động cấu hình & Sẵn sàng chạy offline**: Tự động tải và kiểm tra toàn vẹn (checksum SHA-256) các mô hình ở lần khởi chạy đầu, lưu vào Docker volume và sẵn sàng vận hành lâu dài mà không cần duy trì kết nối Internet.

---

## So sánh nhanh 2 engine STT

| Tiêu chí                          | Engine Zipformer (`zipformer` - Mặc định)           | Engine Gipformer (`gipformer`)                                                                             |
| :-------------------------------- | :-------------------------------------------------- | :--------------------------------------------------------------------------------------------------------- |
| **Mô hình**                       | `hynt/Zipformer-30M-RNNT-6000h`                     | `g-group-ai-lab/gipformer1.5-68M-rnnt`                                                                     |
| **Kiến trúc cốt lõi**             | Zipformer Transducer (INT8 ONNX) qua `sherpa-onnx`  | Zipformer Transducer (INT8 ONNX) qua `sherpa-onnx`                                                         |
| **Số lượng tham số**              | 30 triệu (30M)                                      | 68 triệu (68M)                                                                                             |
| **Tốc độ phản hồi (Latency)**     | Siêu nhanh (< 0.2 giây), độ trễ tối thiểu           | Rất nhanh (< 0.5 giây trên x86 / Pi 5), mượt mà                                                            |
| **Kháng ồn & Môi trường thực tế** | Tốt trong không gian yên tĩnh, cự ly gần            | Xuất sắc, lọc tạp âm môi trường vượt trội (tiếng TV, quạt gió, tiếng trò chuyện xung quanh)                |
| **Đặc trưng nhận diện**           | Rất nhẹ, chuẩn từ vựng câu lệnh gia đình thông dụng | Độ chính xác SOTA, nhận diện câu lệnh đàm thoại tự nhiên và chuẩn xác đa dạng phương ngữ Bắc - Trung - Nam |
| **Mức tiêu thụ tài nguyên**       | Cực thấp (tải CPU tối thiểu)                        | Vừa phải (phù hợp CPU hiện đại)                                                                            |
| **Yêu cầu phần cứng**             | Tối ưu cho Raspberry Pi 4, NAS, thiết bị ít RAM     | Khuyên dùng Raspberry Pi 5, Mini PC x86 (Intel N100, Core i, AMD Ryzen...), máy chủ gia đình               |

---

## So sánh nhanh 2 engine TTS

| Tiêu chí                      | Engine NghiTTS (`nghitts` - Mặc định)                             | Engine ZeroTTS (`zerotts`)                                                                                                                      |
| :---------------------------- | :---------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------- |
| **Kiến trúc cốt lõi**         | VITS qua runtime C++ `sherpa-onnx`                                | Neural Transformer (GGUF Q8_0 / Q4-Hybrid) + MOSS Codec qua runtime C++ GGML                                                                    |
| **Chất lượng âm thanh**       | 22.05 kHz (rõ ràng, mạch lạc, dễ nghe)                            | 48 kHz (chất lượng âm thanh phòng thu, chi tiết cao)                                                                                            |
| **Tốc độ phản hồi (Latency)** | Siêu nhanh (< 0.2 giây), phản hồi gần như tức thì                 | Mượt mà (khoảng 0.5 đến 1.5 giây tùy hiệu năng CPU)                                                                                             |
| **Đặc trưng giọng đọc**       | Rõ ràng, dứt khoát, chuẩn phong cách trợ lý ảo và phát thanh viên | Rất tự nhiên, giàu cảm xúc, nhấn nhá và ngữ điệu chân thực như người thật                                                                       |
| **Yêu cầu phần cứng**         | Rất nhẹ (phù hợp Raspberry Pi 4/5, Mini PC, NAS)                  | Ưu tiên CPU x86 có AVX-512 / AVX2 hoặc ARM DotProd. `ZEROTTS_QUALITY: "auto"` chọn mức khởi điểm theo CPU rồi đo tốc độ tổng hợp trên thiết bị. |
| **Số lượng giọng đọc**        | 20 giọng (Bắc, Trung, Nam)                                        | 8 giọng (Bắc)                                                                                                                                   |

---

## Yêu cầu chuẩn bị

- **Phần cứng**:
  - Thiết bị chạy Docker:
    - **Raspberry Pi 4 / NAS cấu hình thấp**: Hoạt động tối ưu với cấu hình siêu nhẹ `STT_ENGINE: "zipformer"` kết hợp `TTS_ENGINE: "nghitts"`.
    - **Raspberry Pi 5**: Khuyến nghị sử dụng cấu hình `STT_ENGINE: "gipformer"` kết hợp `TTS_ENGINE: "nghitts"` (nhận diện SOTA thông minh, giọng đọc phản hồi tức thì).
    - **x86 Mini PC (Intel N100, Core i3/i5/i7, AMD Ryzen...) / Máy chủ Linux**: Khuyến nghị cấu hình `STT_ENGINE: "gipformer"`, có thể kết hợp cùng `TTS_ENGINE: "nghitts"` (phản hồi siêu nhanh) hoặc `TTS_ENGINE: "zerotts"` (hoạt động tốt nhất trên CPU có AVX-512, đáp ứng vừa đủ trên AVX2).
  - Bộ nhớ RAM: Tối thiểu 1 - 2 GB cho cấu hình nhẹ (`zipformer` + `nghitts`), hoặc từ 3 - 4 GB trở lên nếu chọn `gipformer` hoặc `zerotts`. Dịch vụ tự động kiểm tra kiến trúc/tập lệnh CPU, tổng RAM và RAM khả dụng, sau đó ghi cảnh báo sớm trong log trước khi nạp mô hình khi phát hiện rủi ro thực tế (ví dụ CPU yếu dùng nhiều thread, RAM khả dụng/headroom thấp, `zerotts` trên CPU thiếu AVX2/DotProd (edge), hoặc `zerotts` trên CPU không xác định được CPU variant) kèm khuyến nghị phù hợp về `CPU_THREADS`/tải lượng. Khuyến nghị giảm `CPU_THREADS` chỉ được đưa ra khi CPU có siêu phân luồng (logical/virtual threads) và đang dùng vượt quá số nhân vật lý; trên CPU không siêu phân luồng, giảm thread thường làm giảm hiệu năng. Trường hợp không đọc được CPU flags (một số nền tảng ngoài Linux/macOS) sẽ được ghi nhận là `unknown` thay vì tự động coi là CPU yếu.
  - Dung lượng ổ cứng: Trống khoảng 2 - 4 GB để lưu trữ mô hình nhận diện giọng nói và các giọng đọc TTS.
- **Môi trường & Mạng**:
  - Thiết bị đã cài đặt sẵn **Docker** và **Docker Compose**.
  - Kết nối mạng nội bộ (LAN): Thiết bị chạy Wyoming và máy chủ Home Assistant kết nối chung mạng nội bộ và có thể liên lạc thông suốt với nhau.
  - Cổng mạng: Cổng TCP `10300` khả dụng (chưa bị dịch vụ khác chiếm dụng).
  - Có kết nối Internet ở lần khởi động đầu tiên để hệ thống tải mô hình.

---

## Cài đặt nhanh bằng Docker Compose

Đây là phương thức tiện lợi và được khuyến nghị nhất cho cộng đồng người dùng Home Assistant. Tệp Compose sử dụng ảnh Docker dựng sẵn (pre-built image), bạn không cần tải mã nguồn hay tự biên dịch.

### 1. Tải file cấu hình và khởi chạy

Tạo thư mục làm việc và tải file cấu hình `docker-compose.online.yaml`:

```bash
mkdir -p ~/wyoming-vietnamese && cd ~/wyoming-vietnamese
curl -LO https://raw.githubusercontent.com/luuquangvu/wyoming-vietnamese/main/docker-compose.online.yaml
docker compose -f docker-compose.online.yaml up -d --pull always
```

### 2. Theo dõi quá trình nạp mô hình

Ở lần chạy đầu tiên, container sẽ tự động tải mô hình nhận diện giọng nói (STT Zipformer hoặc Gipformer tùy theo cấu hình `STT_ENGINE`) và các giọng đọc TTS được chọn (thời gian tải thường từ 1 đến 3 phút tùy theo tốc độ mạng):

```bash
docker logs -f wyoming-vietnamese
```

Khi màn hình log xuất hiện thông báo:

```text
Wyoming STT/TTS service is ready at tcp://0.0.0.0:10300
```

Dịch vụ đã nạp xong toàn bộ mô hình và sẵn sàng để kết nối với Home Assistant!

---

## Kết nối với Home Assistant

Sau khi container đã khởi động thành công và mở cổng `10300`, bạn tiến hành kết nối theo các bước sau:

### Bước 1: Thêm tích hợp Wyoming Protocol

1. Trong giao diện Home Assistant, vào mục **Cài đặt (Settings)** > **Thiết bị & Dịch vụ (Devices & Services)**.
2. Bấm vào nút **Thêm tích hợp (Add Integration)** ở góc dưới bên phải.
3. Tìm kiếm **Wyoming Protocol** và chọn nó.
4. Nhập thông tin kết nối:
   - **Host**: Địa chỉ IP mạng LAN của máy chủ đang chạy Docker (ví dụ: `192.168.1.100`).
     _(Lưu ý: Không dùng `localhost` hay `127.0.0.1` nếu Home Assistant và Docker nằm trên hai thiết bị hoặc máy ảo khác nhau)._
   - **Port**: `10300` (hoặc cổng ngoài host bạn đã ánh xạ trong Docker Compose).
5. Bấm **Gửi (Submit)**. Home Assistant sẽ ngay lập tức nhận diện cả 2 dịch vụ STT và TTS tiếng Việt.

### Bước 2: Thiết lập Pipeline trợ lý giọng nói (Assist Pipeline)

1. Vào mục **Cài đặt (Settings)** > **Trợ lý giọng nói (Voice Assistants)**.
2. Chọn trợ lý bạn đang dùng (hoặc bấm **Thêm trợ lý** để tạo một pipeline tiếng Việt mới):
   - **Ngôn ngữ (Language)**: Chọn `Tiếng Việt (Vietnamese)`.
   - **Chuyển lời nói thành văn bản (Speech-to-text)**: Chọn `wyoming_vietnamese`.
   - **Chuyển văn bản thành lời nói (Text-to-speech)**: Chọn `wyoming_vietnamese`, sau đó chọn giọng đọc yêu thích trong danh sách thả xuống.
3. Bấm **Lưu (Save)**.

### Bước 3: Trải nghiệm thực tế

- Nhấp vào biểu tượng **Assist** (góc trên cùng bên phải giao diện Home Assistant).
- Bấm vào biểu tượng micro hoặc gõ lệnh để thử nghiệm:
  - _"Mấy giờ rồi?"_
  - _"Bật đèn phòng khách"_
  - _"Nhiệt độ phòng ngủ hiện tại là bao nhiêu?"_
- Trợ lý Assist sẽ nhận diện chính xác từng câu lệnh tiếng Việt và phản hồi lại bằng giọng đọc truyền cảm!

---

## Tùy chọn bộ nhận diện giọng nói (STT Engine)

Container hỗ trợ 2 bộ nhận diện giọng nói tiếng Việt thông qua biến môi trường `STT_ENGINE`:

1. **`zipformer` (Mặc định)**: Sử dụng mô hình `hynt/Zipformer-30M-RNNT-6000h` (30 triệu tham số) qua runtime `sherpa-onnx`.
   - **Ưu điểm**: Cực kỳ nhẹ, tốc độ suy luận tức thì, tiêu tốn rất ít CPU và RAM.
   - **Phù hợp nhất**: Raspberry Pi 4, thiết bị NAS hoặc hệ thống cần độ trễ phản hồi thấp nhất cho các câu lệnh nhà thông minh thông dụng.
2. **`gipformer`**: Sử dụng mô hình thế hệ mới `g-group-ai-lab/gipformer1.5-68M-rnnt` (68 triệu tham số) từ G-Group AI Lab qua runtime `sherpa-onnx`.
   - **Ưu điểm**: Đạt độ chính xác hàng đầu (SOTA), khả năng kháng ồn vượt trội trong môi trường thực tế (tiếng TV, quạt gió, tiếng nói chuyện xung quanh), bắt chuẩn xác từ ngữ đàm thoại tự nhiên và nhận diện rất tốt cả 3 phương ngữ Bắc - Trung - Nam.
   - **Phù hợp nhất**: Raspberry Pi 5, x86 Mini PC (Intel N100, Core i, AMD Ryzen...) hoặc máy chủ gia đình, khi bạn muốn trợ lý ảo Assist nhận diện thông minh và chuẩn xác nhất.

---

## Danh sách giọng đọc và tùy biến TTS

Container hỗ trợ 2 bộ phát giọng đọc (TTS Engine) thông qua biến môi trường `TTS_ENGINE`:

1. **`nghitts` (Mặc định)**: Sử dụng các giọng đọc **NghiTTS** (mô hình VITS 22.05 kHz) qua runtime C++ `sherpa-onnx`. Tốc độ phản hồi siêu nhanh, chiếm ít tài nguyên, tối ưu hoàn hảo cho Raspberry Pi và Mini PC.
2. **`zerotts`**: Sử dụng mô hình GGUF Q8_0 hoặc Q4-Hybrid kết hợp MOSS Codec 48 kHz qua runtime C++ GGML.

Bạn có thể chỉnh sửa tệp `docker-compose.online.yaml`, thay đổi `TTS_ENGINE` và khai báo các giọng muốn dùng trong `TTS_VOICE` (các mã giọng phân cách bằng dấu phẩy hoặc khoảng trắng):

- Mã giọng đứng **đầu tiên** sẽ luôn là **giọng đọc mặc định**.
- Các mã giọng tiếp theo trong danh sách sẽ được nạp sẵn và hiển thị trong danh mục lựa chọn của Home Assistant.

> [!IMPORTANT]
> Mỗi engine TTS chỉ nhận danh sách mã giọng tương ứng của nó. Không cấu hình lẫn lộn mã giọng của `nghitts` sang `zerotts` hoặc ngược lại.

### Dùng giọng của bạn với ZeroTTS

1. Ghi **3–30 giây** giọng nói rõ, không nhạc nền. Chỉ dùng giọng của bạn hoặc người đã đồng ý. Lưu bản ghi vào thư mục `voices` cạnh `docker-compose.online.yaml`, ví dụ `voices/Uyen Nhi.m4a`.
2. Trong `docker-compose.online.yaml`, bỏ dấu `#` trước dòng `- ./voices:/app/voices:ro` và đặt `TTS_ENGINE: "zerotts"`, `TTS_VOICE: "uyen-nhi, maichi"`. Mã giọng lấy từ tên file, viết thường không dấu và nối các từ bằng `-`.
3. Chạy `docker compose -f docker-compose.online.yaml up -d`. Khi container khởi động xong, vào Home Assistant, chọn **Tải lại (Reload)** cho tích hợp **Wyoming Protocol** để cập nhật danh sách giọng, rồi chọn `uyen-nhi`.

Hỗ trợ WAV, M4A, MP3, FLAC và OGG (tối đa 32 MiB). Lần đầu tạo giọng cần tải thêm khoảng 185 MB. Bản ghi được xử lý ngay trên thiết bị.

### Các cấu hình mẫu thường dùng theo nhu cầu phần cứng

Bạn có thể tùy ý kết hợp `STT_ENGINE` và `TTS_ENGINE` trong tệp `docker-compose.online.yaml` để phù hợp với thiết bị của mình:

#### Cấu hình 1: Siêu nhẹ & Phản hồi tức thì (Mặc định - Tối ưu cho Raspberry Pi 4, NAS)

Sử dụng STT Zipformer kết hợp NghiTTS giúp tối thiểu hóa tải phần cứng, phản hồi câu lệnh gần như không có độ trễ:

```yaml
environment:
  WYOMING_PORT: 10300
  STT_ENGINE: "zipformer"
  TTS_ENGINE: "nghitts"
  TTS_VOICE: "ngoc-huyen-moi, duy-onyx-moi"
  LOG_LEVEL: "info"
```

#### Cấu hình 2: Cân bằng hoàn hảo - Nhận diện SOTA thông minh, TTS mượt mà (Khuyên dùng cho Pi 5, Mini PC N100)

Sử dụng STT Gipformer 1.5 68M giúp kháng ồn và nhận diện phương ngữ xuất sắc, kết hợp NghiTTS để giọng đọc phản hồi nhanh tức thì:

```yaml
environment:
  WYOMING_PORT: 10300
  STT_ENGINE: "gipformer"
  TTS_ENGINE: "nghitts"
  TTS_VOICE: "ngoc-huyen-moi, duy-onyx-moi"
  LOG_LEVEL: "info"
```

#### Cấu hình 3: Chất lượng cao toàn diện - Nhận diện SOTA đỉnh cao & Giọng đọc phòng thu 48 kHz (Dành cho Mini PC x86 / Homelab có CPU hỗ trợ AVX-512 hoặc AVX2)

Kết hợp STT Gipformer 1.5 SOTA và TTS ZeroTTS Neural 48 kHz mang lại trải nghiệm trợ lý nhà thông minh đỉnh cao, tự nhiên và giàu cảm xúc như người thật (lưu ý: ZeroTTS hoạt động tốt nhất trên CPU hỗ trợ AVX-512, đáp ứng vừa đủ trên AVX2, không khuyến nghị cho các đời CPU cũ hơn):

```yaml
environment:
  WYOMING_PORT: 10300
  STT_ENGINE: "gipformer"
  TTS_ENGINE: "zerotts"
  TTS_VOICE: "maichi, hamy, huuduc, quangminh, tiendat"
  LOG_LEVEL: "info"
```

> [!TIP]
> Biến môi trường chỉ có hiệu lực khi container được tạo mới. Sau khi chỉnh sửa `STT_ENGINE`, `TTS_ENGINE` hoặc `TTS_VOICE`, bạn hãy chạy lệnh sau để Docker áp dụng ngay cấu hình mới:
>
> ```bash
> docker compose -f docker-compose.online.yaml up -d --pull always --force-recreate
> ```

### Bảng mã giọng đọc engine NghiTTS (VITS 22.05 kHz)

| Mã giọng (`id`)        | Tên hiển thị         | Vùng miền / Đặc trưng phong cách                                                                 |
| :--------------------- | :------------------- | :----------------------------------------------------------------------------------------------- |
| `ngoc-huyen-moi`       | Ngọc Huyền (mới)     | Nữ miền Bắc (trong trẻo, tự nhiên, thích hợp làm trợ lý hàng ngày, đọc review và tin tức)        |
| `ban-mai`              | Ban Mai              | Nữ miền Bắc (dịu dàng, chuẩn phát thanh viên, rất truyền cảm)                                    |
| `thanh-phuong-viettel` | Thanh Phương Viettel | Nữ miền Bắc (rõ ràng, lưu loát, dứt khoát, chuẩn phong cách tổng đài và trợ lý ảo chuyên nghiệp) |
| `mai-phuong`           | Mai Phương           | Nữ miền Bắc (nhẹ nhàng, ấm áp, thích hợp đọc sách nói và tin tức dài)                            |
| `phuong-trang`         | Phương Trang         | Nữ miền Bắc (trầm ấm, truyền cảm, phong cách thuyết minh)                                        |
| `duy-onyx-moi`         | Duy Onyx (mới)       | Nam miền Bắc (trầm ấm, hiện đại, ngữ điệu tự nhiên, rất hợp làm giọng trợ lý nam)                |
| `duy-oryx`             | Duy Oryx             | Nam miền Bắc (trầm, đĩnh đạc, chững chạc)                                                        |
| `minh-khang`           | Minh Khang           | Nam miền Bắc (trẻ trung, năng động, cuốn hút, phong cách kênh Kiến Giải Mã)                      |
| `minh-quang`           | Minh Quang           | Nam miền Bắc (chững chạc, phát âm chuẩn, phong cách bản tin thời sự)                             |
| `manh-dung`            | Mạnh Dũng            | Nam miền Bắc (hào sảng, khỏe khoắn, dứt khoát, phong cách phóng sự - ký sự)                      |
| `chieu-thanh`          | Chiếu Thành          | Nam miền Nam (chất giọng trầm ấm, phong cách đọc truyện kiếm hiệp và dã sử)                      |
| `thien-tam`            | Thiện Tâm            | Nam miền Nam (từ tốn, sâu lắng, điềm tĩnh, phong cách audio tâm sự và triết lý)                  |
| `ngoc-ngan`            | Ngọc Ngạn            | Nam miền Bắc (trầm, hóm hỉnh, phong cách MC kể chuyện Paris By Night đặc trưng)                  |
| `tran-thanh`           | Trấn Thành           | Nam miền Nam (hoạt ngôn, biểu cảm đa dạng, sinh động và vui vẻ)                                  |
| `viet-thao`            | Việt Thảo            | Nam miền Nam (hóm hỉnh, hoạt náo, gần gũi, phong cách MC sân khấu)                               |
| `tai-an`               | Tài An               | Nam miền Bắc (rành mạch, phong cách thuyết minh lịch sử CD Media)                                |
| `lac-phi`              | Lạc Phi              | Nữ miền Bắc (truyền cảm, phong cách thuyết minh và review phim)                                  |
| `my-tam`               | Mỹ Tâm               | Nữ miền Trung / Nam (chất giọng ấm áp đặc trưng của ca sĩ Mỹ Tâm)                                |
| `my-tam-real`          | Mỹ Tâm Real          | Nữ miền Trung / Nam (chất giọng đặc trưng của ca sĩ Mỹ Tâm, tự nhiên và chân thực)               |
| `adam`                 | adam                 | Nam quốc tế (âm sắc ElevenLabs Adam đọc tiếng Việt chuẩn xác)                                    |

### Bảng mã giọng đọc engine ZeroTTS (Neural 48 kHz)

| Mã giọng (`id`) | Tên hiển thị | Vùng miền / Đặc trưng phong cách                                                          |
| :-------------- | :----------- | :---------------------------------------------------------------------------------------- |
| `maichi`        | Mai Chi      | Nữ miền Bắc (nhẹ nhàng, thân thiện, tự nhiên như trò chuyện ngoài đời thực)               |
| `baotrang`      | Bảo Trang    | Nữ miền Bắc (phong thái trưởng thành, đĩnh đạc, rõ ràng, trung tính, rất hợp đọc tin tức) |
| `giahuy`        | Gia Huy      | Nam miền Bắc (giọng trẻ, trầm ấm, tâm tình, thích hợp kể chuyện và đối thoại thân mật)    |
| `hamy`          | Hà My        | Nữ miền Bắc (giọng trẻ, tông cao trong sáng, biểu cảm sinh động, phong cách năng động)    |
| `huuduc`        | Hữu Đức      | Nam miền Bắc (chất giọng lớn tuổi, điềm đạm, trầm ấm, phong cách kể chuyện truyền thống)  |
| `kimoanh`       | Kim Oanh     | Nữ miền Bắc (độ tuổi trung niên, ấm áp, giàu cảm xúc, phong cách đọc truyện và tâm tình)  |
| `quangminh`     | Quang Minh   | Nam miền Bắc (giọng trẻ, dứt khoát, sáng rõ, chuẩn phong cách phát thanh viên tin tức)    |
| `tiendat`       | Tiến Đạt     | Nam miền Bắc (giọng trẻ, sôi nổi, năng lượng cao, phong cách bình luận viên)              |

---

## Cấu hình chi tiết và Tùy chọn nâng cao

### Các biến môi trường thường dùng trong Compose

| Biến môi trường |           Mặc định            | Mô tả chi tiết                                                                                                                                               |
| :-------------- | :---------------------------: | :----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `WYOMING_PORT`  |            `10300`            | Cổng TCP dịch vụ lắng nghe cho giao thức Wyoming.                                                                                                            |
| `STT_ENGINE`    |          `zipformer`          | Bộ nhận diện giọng nói STT: `zipformer` (30M, siêu nhẹ, phản hồi tức thì) hoặc `gipformer` (Gipformer 1.5 68M SOTA, kháng ồn và nhận diện 3 miền vượt trội). |
| `TTS_ENGINE`    |           `nghitts`           | Bộ tạo giọng đọc: `nghitts` (nhẹ, nhanh qua sherpa-onnx) hoặc `zerotts` (AI Neural 48 kHz qua GGML C-FFI).                                                   |
| `TTS_VOICE`     | _(giọng mặc định của engine)_ | Danh sách mã giọng kích hoạt, phân cách bằng dấu phẩy hoặc khoảng trắng (giọng đầu tiên là mặc định).                                                        |
| `LOG_LEVEL`     |            `info`             | Mức độ chi tiết của nhật ký hệ thống (`debug`, `info`, `warning`, `error`).                                                                                  |
| `TZ`            |      _(Chưa thiết lập)_       | Múi giờ hệ thống để log hiển thị đúng giờ địa phương (ví dụ: `Asia/Ho_Chi_Minh`; chỉ có hiệu lực khi được truyền vào container).                             |

### Tinh chỉnh nâng cao (Dành cho người dùng chuyên sâu)

Khi cần tối ưu hiệu năng hoặc kiểm soát chi tiết hơn, bạn có thể bổ sung các biến sau vào mục `environment` trong tệp Compose:

| Biến môi trường            | Mặc định | Mô tả chi tiết                                                                                                                                                                                                                                                                                                                                                                                                                                |
| :------------------------- | :------: | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ZEROTTS_QUALITY`          |  `auto`  | ZeroTTS: đo và lưu preset với `auto`, hoặc chọn `ultra` (Q8_0 + FP32, 16 codebook), `high`, `balanced`, `medium`, `low` (Q4-Hybrid + INT8, lần lượt 16, 14, 12, 10 codebook). **Khi nâng cấp, đổi `high` cũ thành `ultra` nếu muốn giữ Q8_0.**                                                                                                                                                                                                |
| `CPU_THREADS`              |   `0`    | Số luồng CPU sử dụng cho việc suy luận (`0` là tự động nhận diện và tận dụng toàn bộ số luồng CPU khả dụng). ZeroTTS chia luồng cân bằng giữa GGML và codec: codec nhận `N//2`, GGML nhận phần còn lại; với 1 luồng, hai phần dùng chung và pipeline tắt. Trên CPU có siêu phân luồng (SMT), nên giới hạn `CPU_THREADS` không vượt quá số nhân vật lý để tránh tranh chấp luồng ảo; trên CPU không SMT, giảm luồng thường làm giảm hiệu năng. |
| `OFFLINE`                  | `false`  | Khi đặt thành `true`, container sẽ chặn mọi yêu cầu tải mô hình qua Internet và chỉ sử dụng các mô hình đã có sẵn trong volume.                                                                                                                                                                                                                                                                                                               |
| `TTS_PARAGRAPH_SILENCE_MS` |  `600`   | Khoảng lặng tối thiểu giữa các đoạn văn hoặc khi xuống dòng (đơn vị: mili-giây, chỉ áp dụng cho engine `nghitts`).                                                                                                                                                                                                                                                                                                                            |
| `TTS_SENTENCE_SILENCE_MS`  |  `400`   | Khoảng lặng tối thiểu giữa các câu kết thúc bằng dấu `.`, `!`, `?` (đơn vị: mili-giây, chỉ áp dụng cho engine `nghitts`). Bạn có thể tăng giá trị này nếu muốn giọng đọc khoan thai, chậm rãi hơn.                                                                                                                                                                                                                                            |
| `TTS_CLAUSE_SILENCE_MS`    |  `200`   | Khoảng lặng tối thiểu sau các dấu ngắt vế câu `,`, `;`, `:` (đơn vị: mili-giây, chỉ áp dụng cho engine `nghitts`).                                                                                                                                                                                                                                                                                                                            |
| `MAX_STT_AUDIO_SECONDS`    | `120.0`  | Thời lượng âm thanh tối đa cho một lượt nhận diện giọng nói STT (giây).                                                                                                                                                                                                                                                                                                                                                                       |
| `MAX_TTS_TEXT_CHARS`       |  `2000`  | Giới hạn độ dài tối đa của văn bản gửi đến TTS trong một yêu cầu (ký tự).                                                                                                                                                                                                                                                                                                                                                                     |

Khi khởi động, dịch vụ kiểm tra kiến trúc/tập lệnh CPU và RAM (cả dung lượng lẫn RAM khả dụng), dùng tổng dung lượng RAM để xếp hạng bộ nhớ (tier) và tự điều chỉnh số giọng NghiTTS được nạp trước cùng giới hạn bộ nhớ đệm; RAM khả dụng và khả năng CPU được dùng cho kiểm tra cảnh báo sớm ngay trước khi nạp mô hình. Cảnh báo xuất hiện khi có rủi ro thực tế: tổng RAM thấp hoặc không xác định, CPU yếu/không có tập lệnh tối ưu kèm `CPU_THREADS` cao, CPU ít nhân, RAM khả dụng thấp/headroom thấp hoặc không xác định, hoặc engine TTS không phù hợp với CPU (với `zerotts`: CPU thiếu AVX2/DotProd được ghi nhận là CPU variant loại edge, tách biệt với trường hợp không xác định được CPU variant; cảnh báo do không xác định được CPU variant chỉ áp dụng cho `zerotts`). Log nêu lý do và khuyến nghị phù hợp; khuyến nghị giảm `CPU_THREADS` chỉ áp dụng khi phát hiện siêu phân luồng (virtual/SMT) và số luồng vượt số nhân vật lý; nguy cơ tiến trình hoặc thiết bị bị treo, bị kill mà không có traceback Python chỉ được nêu trong cảnh báo rủi ro nghiêm trọng. Các nội dung TTS sinh ra được lưu trữ tạm thời trong bộ nhớ đệm. Bộ nhớ đệm trong RAM sẽ mất khi dịch vụ khởi động lại; bộ nhớ đệm trong ổ đĩa (`cache` volume) sẽ được giữ nguyên. Các nội dung TTS đã lưu trong bộ nhớ đệm ổ đĩa sẽ tự động xóa sau 30 ngày không được sử dụng.

> [!IMPORTANT]
> Các Docker volume `cache` và `models` đóng vai trò lưu trữ toàn bộ các mô hình AI và các nội dung TTS được sinh ra. Bạn **không nên xóa** hai volume này để container có thể khởi động lại tức thì và hoạt động hoàn toàn ngoại tuyến (offline).

---

### Tự chọn preset ZeroTTS

Lần đầu chạy `auto`, log INFO báo đang tìm preset tối ưu. **Cổng Wyoming chưa mở trong lúc đo**, nên cả STT và TTS chỉ nhận yêu cầu sau khi khởi tạo xong. Hãy đợi log `Wyoming STT/TTS service is ready`.

Hệ thống dự đoán một preset theo tập lệnh CPU, số nhân và số luồng khả dụng rồi làm nóng mô hình. Trước vòng đo đầu tiên, hệ thống chờ tải CPU dưới 20% trong 3 giây liên tiếp, kiểm tra mỗi giây. Trên Linux, hệ thống đọc `/proc/stat` cho các CPU mà tiến trình được phép sử dụng (kể cả giới hạn Docker `cpuset`) và tính cả thời gian chờ I/O. Nếu không xác định được danh sách CPU hoặc Docker chỉ giới hạn CPU bằng quota, số liệu có thể phản ánh tải toàn máy chủ.

Nếu không đọc được số liệu ngay từ đầu, hệ thống chờ 3 giây. Nếu mất số liệu giữa chừng, hệ thống bắt đầu đếm lại 3 giây ổn định khi có đủ mẫu mới. Sau tối đa 20 giây, nếu chưa xác nhận được CPU ổn định, hệ thống vẫn đo nhưng không lưu kết quả thấp hơn preset dự đoán. Khi dùng lại preset đã lưu, hệ thống bỏ qua bước chờ và đo.

Mỗi vòng đo ba câu cố định và lấy trung vị riêng cho RTF và thời gian tới đoạn âm thanh đầu tiên. Nếu RTF vượt 0,8 hoặc thời gian vượt 500 ms, hệ thống đo lại cùng preset trước khi hạ mức. Nếu hai vòng cho kết quả trái nhau, vòng thứ ba quyết định. Hệ thống nghỉ 2 giây trước mỗi vòng xác nhận. **Phải có hai vòng vượt ngưỡng mới hạ mức.** Nếu chỉ vòng đầu vượt ngưỡng, hệ thống giữ nguyên preset.

Nếu ngay vòng đầu RTF dưới 0,65 và thời gian dưới 400 ms, hệ thống thử tăng một mức. Trong khoảng còn lại, hệ thống giữ nguyên preset. Nếu tăng quá mức, hệ thống quay lại mức đã đạt mà không đo lại. Nếu `low` vẫn chậm, hệ thống giữ `low` và ghi cảnh báo. Chuyển giữa `high` và `ultra` có thể cần tải thêm mô hình.

**Ảnh Docker của dự án đã có sẵn thư viện GGML.** Khi khởi động, container chọn phiên bản phù hợp với CPU và không cần biên dịch lại. Lần đầu chạy `auto`, thiết bị vẫn cần thời gian để tải mô hình nếu chưa có, nạp mô hình và đo hiệu năng.

Benchmark chạy trong tiến trình riêng. Mỗi lần nạp và làm nóng mô hình để đo có giới hạn 90 giây; mỗi vòng đo có tối đa 30 giây (tối đa ba vòng mỗi mức). Khi đo quá hạn, hệ thống dừng tiến trình đó và hạ một mức hoặc quay lại mức đã đạt, không lưu kết quả của lần khởi động này. Các giới hạn này không bao gồm thời gian tải mô hình hay khởi tạo dịch vụ thực tế.

Khi chạy trực tiếp từ mã nguồn, nếu không nạp được thư viện GGML có sẵn, hệ thống có thể biên dịch thư viện trước khi đo. Bước biên dịch có tối đa 30 phút, trong đó `cmake --build` có tối đa 10 phút.

Nếu thư viện thiếu hàm `zerotts_set_max_codebooks`, hệ thống chỉ đo ở độ sâu đầy đủ (16 codebook). Với thư viện này, `auto` có thể chọn `high` hoặc `ultra` ngay cả khi CPU được dự đoán ở mức thấp hơn. Hệ thống bỏ qua vòng xác nhận khi không thể hạ mức, nhưng vẫn đo xác nhận trước khi chuyển từ Q8 sang Q4.

Kết quả nằm trong `CACHE_DIR/zerotts_preset.json` (mặc định `/app/.cache/zerotts_preset.json`). Giữ volume `cache` để dùng lại khi khởi động. Xóa riêng tệp này để đo lại. Hệ thống cũng đo lại nếu tệp hỏng, thông tin CPU nhận diện được, số luồng, phiên bản hiệu chỉnh, revision mô hình hoặc nội dung thư viện ZeroTTS/GGML thay đổi. Nếu ảnh Docker mới chỉ thay đổi thời gian sửa tệp thư viện, kết quả vẫn được dùng lại. Kết quả chỉ được lưu sau khi engine phục vụ khởi tạo thành công với đúng mô hình, codec và số codebook. Nếu thiếu mô hình hoặc việc nâng cấp thất bại, hệ thống ưu tiên cấu hình đã chạy được và giữ nguyên tệp cũ.

Khi chỉ còn Q8, hệ thống có thể dùng Q8 ở số codebook thấp hơn. Nếu codec INT8 không nạp được, engine có thể dùng FP32. Cấu hình thực tế nằm ngoài năm preset được công bố là `custom` và không ghi vào tệp preset. Nếu không có mức nào đo thành công, dịch vụ dừng khởi động để tránh nạp lại mô hình vừa bị treo trong tiến trình chính.

Chọn preset thủ công hoặc chỉ định `ZEROTTS_MODEL` cụ thể hay `ZEROTTS_MAX_CODEBOOKS` sẽ bỏ qua bước đo và giữ nguyên tệp đã lưu. `ZEROTTS_MODEL=auto` hoặc `default` vẫn tôn trọng preset thủ công. Quay lại `auto` và bỏ các tùy chỉnh này để dùng lại kết quả.

## Các phương án triển khai khác

### 1. Cài đặt dưới dạng Home Assistant Add-on

Nếu bạn đang sử dụng **Home Assistant OS (HAOS)** hoặc **Home Assistant Supervised** và muốn cài đặt trực tiếp dạng Add-on chỉ bằng vài cú click chuột từ giao diện của Home Assistant, vui lòng tham khảo kho Add-on: [luuquangvu/ha-addons](https://github.com/luuquangvu/ha-addons).

### 2. Chạy nhanh bằng lệnh `docker run`

Nếu không muốn tạo file Docker Compose, bạn có thể khởi chạy trực tiếp bằng một dòng lệnh Docker:

```bash
docker run -d \
  --name wyoming-vietnamese \
  --restart unless-stopped \
  -p 10300:10300 \
  -e STT_ENGINE="zipformer" \
  -e TTS_ENGINE="nghitts" \
  -e TTS_VOICE="ngoc-huyen-moi, duy-onyx-moi" \
  -v wyoming-vietnamese-cache:/app/.cache \
  -v wyoming-vietnamese-models:/app/models \
  ghcr.io/luuquangvu/wyoming-vietnamese:latest
```

_(Nếu thiết bị có cấu hình tốt hơn như Pi 5 hoặc Mini PC x86, bạn có thể đổi thành `-e STT_ENGINE="gipformer"` để nhận diện giọng nói chuẩn xác hơn)._

Khi muốn cập nhật ảnh mới hoặc thay đổi biến môi trường, hãy tải ảnh mới nhất, xóa container cũ rồi khởi chạy lại. Hai volume có tên (`wyoming-vietnamese-cache` và `wyoming-vietnamese-models`) vẫn được giữ nguyên nên mô hình không cần phải tải lại:

```bash
docker pull ghcr.io/luuquangvu/wyoming-vietnamese:latest
docker rm -f wyoming-vietnamese
```

### 3. Tự biên dịch ảnh Docker từ mã nguồn

Dành cho các lập trình viên hoặc người dùng muốn tùy biến sâu mã nguồn:

```bash
git clone https://github.com/luuquangvu/wyoming-vietnamese.git
cd wyoming-vietnamese
docker compose up --build -d
```

---

## Xử lý sự cố thường gặp (Troubleshooting)

### 1. Home Assistant báo lỗi không kết nối được tới Wyoming Protocol ("Failed to connect")

- **Kiểm tra trạng thái container**: Chạy lệnh `docker ps` xem container `wyoming-vietnamese` có đang trong trạng thái `Up` (đang chạy) hay không.
- **Xem log container**: Chạy lệnh `docker logs wyoming-vietnamese` để kiểm tra xem dịch vụ đã in dòng thông báo sẵn sàng ở cổng `10300` chưa.
- **Kiểm tra tường lửa (Firewall)**: Đảm bảo cổng `10300` trên máy chủ Docker không bị chặn bởi tường lửa hệ điều hành (như UFW, iptables trên Linux, hoặc Windows Firewall).
- **Kiểm tra địa chỉ IP**: Nhập chính xác địa chỉ IP trong mạng LAN của máy chủ Docker (ví dụ `192.168.1.100`), không sử dụng `localhost` nếu Home Assistant và Docker nằm trên hai thiết bị hoặc máy ảo khác nhau.

### 2. Container khởi động chậm hoặc bị thoát (exit) ở lần chạy đầu tiên

- **Kiểm tra kết nối Internet**: Container chỉ cần kết nối Internet khi các mô hình STT hoặc giọng đọc TTS được chọn chưa có sẵn trong volume lưu trữ. Hệ thống chỉ tự động tải về khi `OFFLINE: false` (mặc định). Hãy kiểm tra kết nối mạng của máy chủ Docker nếu container cần tải các tệp còn thiếu, hoặc đảm bảo đã có đủ mô hình trong volume nếu bạn bật chế độ ngoại tuyến (`OFFLINE: true`).
- **Xem tiến trình tải**: Mở log thời gian thực bằng lệnh `docker logs -f wyoming-vietnamese` để theo dõi tiến độ tải file và xác thực mã băm SHA-256.
- **Cấu hình phần cứng hạn chế**: Nếu thiết bị có dung lượng RAM thấp (dưới 2 GB), hãy chọn `STT_ENGINE: "zipformer"`, `TTS_ENGINE: "nghitts"` và chỉ cấu hình từ 1 đến 2 giọng đọc cần thiết nhất để tối ưu hóa bộ nhớ.

### 3. Đã đổi giọng trong `TTS_VOICE` nhưng Home Assistant không hiển thị giọng mới

- Biến môi trường trong Docker Compose chỉ được áp dụng khi container được tái tạo (recreate). Sau khi chỉnh sửa file cấu hình, bạn chạy lệnh:

  ```bash
  docker compose -f docker-compose.online.yaml up -d --pull always --force-recreate
  ```

- Sau khi container khởi động lại xong, hãy vào Home Assistant > **Cài đặt (Settings)** > **Thiết bị & Dịch vụ (Devices & Services)** > tìm tích hợp **Wyoming Protocol** > bấm vào biểu tượng dấu 3 chấm góc phải và chọn **Tải lại (Reload)** để Home Assistant đồng bộ danh sách giọng mới.

### 4. Giọng đọc bị giật cục hoặc phản hồi chậm khi dùng engine ZeroTTS

- **Chuyển sang cấu hình tối ưu hoặc hạ mức chất lượng (`ZEROTTS_QUALITY: "auto"`, `"medium"` hoặc `"low"`)**: Mặc định hệ thống tự động chọn mô hình và codec tối ưu theo CPU (`ZEROTTS_QUALITY: "auto"`). Nếu bạn chạy ZeroTTS trên CPU x86 không có AVX2 (như Intel Celeron N5105, J4125) hoặc thiết bị ARM thiếu DotProd (như Pi 4), bạn có thể đặt `ZEROTTS_QUALITY: "medium"` hoặc `"low"` để kích hoạt mô hình Q4-Hybrid (Mixed Precision) kết hợp MOSS Codec INT8 và tối ưu codebooks, giúp giảm mạnh áp lực bộ nhớ đệm CPU, giải phóng băng thông RAM và cải thiện đáng kể tốc độ phát (hướng tới RTF tiệm cận hoặc dưới 1.0 trên nhiều cấu hình phổ thông) trong khi các lớp Attention và Head vẫn được giữ ở Q8 để duy trì chất âm trong trẻo, không lo bị rè méo tiếng.
- **Hoặc chuyển sang engine NghiTTS (`TTS_ENGINE: "nghitts"`)**: Nếu phần cứng rất giới hạn (như NAS cũ, Pi 4), NghiTTS với mô hình VITS siêu nhẹ sẽ mang lại tốc độ phản hồi gần như tức thì.

### 5. Nhận diện giọng nói chưa chính xác hoặc môi trường có nhiều tạp âm

- **Đổi sang engine Gipformer**: Nếu bạn nhận thấy trợ lý Assist nhận diện câu lệnh chưa chuẩn xác khi phòng có tiếng tivi, quạt gió, tiếng trẻ em nô đùa hoặc khi các thành viên nói giọng địa phương (miền Trung, miền Nam), hãy đổi sang engine **`gipformer`** (`STT_ENGINE: "gipformer"`). Mô hình Gipformer 1.5 68M có khả năng lọc nhiễu môi trường và bắt từ vựng tiếng Việt thực tế vượt trội.
- **Cân nhắc tài nguyên phần cứng**: Gipformer yêu cầu năng lực xử lý CPU tốt hơn so với Zipformer (khuyên dùng trên Raspberry Pi 5 hoặc Mini PC x86 như Intel N100 trở lên) để đảm bảo độ trễ thấp nhất. Nếu bạn đang chạy Raspberry Pi 4 cấu hình thấp, `zipformer` vẫn là lựa chọn hàng đầu để giữ độ trễ tối thiểu.

---

## Đóng góp và Hỗ trợ

- Báo lỗi hoặc đề xuất tính năng mới qua [GitHub Issues](https://github.com/luuquangvu/wyoming-vietnamese/issues). Vui lòng đính kèm log liên quan (và lưu ý che đi các thông tin nhạy cảm nếu có).
- Mọi đóng góp cải tiến mã nguồn thông qua Pull Requests đều rất được hoan nghênh!

---

## Lời cảm ơn

Dự án được xây dựng và hoàn thiện dựa trên các công trình mã nguồn mở xuất sắc:

- [nghimestudio/nghitts](https://github.com/nghimestudio/nghitts): Cung cấp các mô hình giọng đọc tiếng Việt (TTS) chất lượng cao cho engine `nghitts`.
- [zeroweight-ai/ZeroTTS](https://github.com/zeroweight-ai/ZeroTTS): Cung cấp mô hình ngôn ngữ giọng nói ZeroTTS và runtime C++ GGML cho engine `zerotts`.
- [hynt](https://huggingface.co/hynt): Cung cấp mô hình nhận diện giọng nói tiếng Việt `Zipformer-30M-RNNT-6000h` (STT).
- [g-group-ai-lab](https://huggingface.co/g-group-ai-lab): Cung cấp mô hình nhận diện giọng nói tiếng Việt `gipformer1.5-68M-rnnt` (STT).
- [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx): Thư viện suy luận offline tối ưu cao cho cả STT và TTS.
- [Wyoming Protocol](https://github.com/OHF-Voice/wyoming): Chuẩn giao thức mở cho trợ lý giọng nói trong hệ sinh thái Home Assistant.

> [!NOTE]
> Các dự án, thư viện và mô hình nêu trên có thể được phát hành dưới các giấy phép khác nhau. Bản quyền và điều kiện giấy phép của từng thành phần vẫn thuộc về các tác giả tương ứng; các phần trong dự án này có sử dụng, phân phối lại hoặc dựa trên các thành phần đó sẽ tuân theo giấy phép của dự án/thành phần tương ứng. Vui lòng tham khảo giấy phép gốc trong kho mã nguồn của từng dự án để biết chi tiết.

---

## Giấy phép

Phần mã nguồn gốc của dự án được phát hành dưới giấy phép mã nguồn mở **MIT License**. Xem chi tiết tại tệp [LICENSE](LICENSE).

Giấy phép MIT này không thay thế giấy phép của các thư viện, mô hình hoặc tài nguyên bên thứ ba được sử dụng trong dự án; các thành phần đó vẫn tuân theo giấy phép riêng của chúng.
