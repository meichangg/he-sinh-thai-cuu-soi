import mesa
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ============================================================
# 1. CẤU HÌNH MÔ HÌNH
# ============================================================
RONG, CAO = 20, 20

SO_CUU = 90
SO_SOI = 12

THOI_GIAN_MOC_CO = 15

# Năng lượng khi ăn thức ăn.
NANG_LUONG_CO = 5.0
NANG_LUONG_NHAN_KHI_AN_CUU = 20.0

# Năng lượng khởi tạo của từng loài.
NANG_LUONG_BD_CUU = 6.0
NANG_LUONG_BD_SOI = 14.0

# Ngưỡng và xác suất sinh sản riêng cho từng loài.
NANG_LUONG_SINH_SAN_CUU = 8.0
NANG_LUONG_SINH_SAN_SOI = 16.0

TY_LE_SINH_CUU = 0.06
TY_LE_SINH_SOI = 0.025

# Phạm vi tìm kiếm thức ăn.
TAM_NHIN_CUU = 3
TAM_NHIN_SOI = 5

# Cừu phát hiện Sói trong bán kính này thì bỏ chạy.
TAM_NHIN_CUU_THAY_SOI = 2
# Cừu cách nhau tối đa bấy nhiêu ô thì coi là cùng đàn (báo động lan truyền).
BAN_KINH_DAN_CUU = 2

# Sói cách nhau tối đa bấy nhiêu ô thì coi là cùng bầy (săn chung, chia mồi).
BAN_KINH_BAY_SOI = 4

# Xác suất Sói bắt được Cừu khi đứng cùng ô.
TY_LE_BAT = 0.90

# Chế độ hành vi.
#   Cừu: "rieng" = chỉ con nào thấy Sói mới chạy; "dan" = một con thấy, cả đàn chạy.
#   Sói: "don" = mỗi con săn một mình; "bay" = cả bầy đuổi chung một con mồi, chia mồi.
CHE_DO_CUU = "dan"
CHE_DO_SOI = "don"

SEED = 42


# ============================================================
# 2. HÀM HỖ TRỢ TÍNH TOÁN
# ============================================================

def vector_torus(pos1, pos2, width=RONG, height=CAO):
    """Vector ngắn nhất từ pos1 đến pos2 trên không gian vòng."""
    dx = pos2[0] - pos1[0]
    dy = pos2[1] - pos1[1]
    if dx > width / 2:
        dx -= width
    elif dx < -width / 2:
        dx += width
    if dy > height / 2:
        dy -= height
    elif dy < -height / 2:
        dy += height
    return np.array([dx, dy], dtype=float)


def kc_binh_phuong(pos1, pos2):
    """Bình phương khoảng cách trên lưới vòng."""
    v = vector_torus(pos1, pos2)
    return np.dot(v, v)


# ============================================================
# 3. LỚP CỎ
# ============================================================

class OCo(mesa.Agent):

    def __init__(self, model):
        super().__init__(model)
        self.da_moc = True
        self.dem_moc = 0

    def bi_an(self):
        """Cỏ bị ăn và bắt đầu đếm thời gian mọc lại."""
        if self.da_moc:
            self.da_moc = False
            self.dem_moc = THOI_GIAN_MOC_CO

    def step(self):
        """Cỏ tự mọc lại sau thời gian quy định."""
        if not self.da_moc:
            self.dem_moc -= 1
            if self.dem_moc <= 0:
                self.da_moc = True
                self.dem_moc = 0


# ============================================================
# 4. LỚP ĐỘNG VẬT CHUNG
# ============================================================

class DongVat(mesa.Agent):

    def __init__(self, model, nang_luong):
        super().__init__(model)
        self.nang_luong = nang_luong

    def cac_o_ke(self, moore):
        return list(
            self.model.grid.get_neighborhood(
                self.pos, moore=moore, include_center=False
            )
        )

    def di_ve_phia(self, muc_tieu, moore=False):
        """Đi một ô về phía mục tiêu; không có mục tiêu thì đi ngẫu nhiên."""
        if self.pos is None or muc_tieu == self.pos:
            return
        cac_o = self.cac_o_ke(moore)
        if not cac_o:
            return
        if muc_tieu is None:
            o_moi = self.model.random.choice(cac_o)
        else:
            self.model.random.shuffle(cac_o)
            o_moi = min(cac_o, key=lambda o: kc_binh_phuong(o, muc_tieu))
        self.model.grid.move_agent(self, o_moi)

    def tieu_hao_nang_luong(self):
        """Mỗi lượt mất 1 năng lượng; về 0 thì chết."""
        if self.pos is None:
            return
        self.nang_luong -= 1.0
        if self.nang_luong <= 0:
            self.chet()

    def chet(self):
        if self.pos is not None:
            self.model.grid.remove_agent(self)
        self.remove()


# ============================================================
# 5. LỚP CỪU
# ============================================================

class Cuu(DongVat):

    def __init__(self, model, nang_luong):
        super().__init__(model, nang_luong)
        # Vị trí mối nguy (Sói) mà Cừu đang chạy trốn; None = không sợ.
        self.nguon_nguy = None

    def tim_co_xanh(self):
        cac_o = self.model.grid.get_neighborhood(
            self.pos, moore=True, include_center=True,
            radius=self.model.tam_nhin_cuu
        )
        o_co = [
            o for o in cac_o
            if any(isinstance(t, OCo) and t.da_moc
                   for t in self.model.grid.get_cell_list_contents([o]))
        ]
        if not o_co:
            return None
        return min(o_co, key=lambda o: kc_binh_phuong(self.pos, o))

    def an_co_tai_cho(self):
        if self.pos is None:
            return False
        for tn in self.model.grid.get_cell_list_contents([self.pos]):
            if isinstance(tn, OCo) and tn.da_moc:
                tn.bi_an()
                self.nang_luong += NANG_LUONG_CO
                self.model.cuu_an_co += 1
                return True
        return False

    def chay_tron(self):
        """Chạy một ô (4 hướng) ra xa mối nguy nhất có thể."""
        cac_o = self.cac_o_ke(moore=False)
        self.model.random.shuffle(cac_o)
        o_moi = max(cac_o, key=lambda o: kc_binh_phuong(o, self.nguon_nguy))
        self.model.grid.move_agent(self, o_moi)
        self.model.luot_cuu_chay += 1

    def step(self):
        if self.pos is None:
            return
        self.model.luot_cuu += 1
        if self.nguon_nguy is not None:
            # Đang hoảng: bỏ ăn để chạy, chỉ ăn nếu chạy vào đúng ô có cỏ.
            self.chay_tron()
            self.an_co_tai_cho()
        else:
            da_an = self.an_co_tai_cho()
            if not da_an:
                self.di_ve_phia(self.tim_co_xanh())
                self.an_co_tai_cho()
        self.tieu_hao_nang_luong()
        if self.pos is None:
            return
        if (self.nang_luong >= NANG_LUONG_SINH_SAN_CUU
                and self.model.random.random() < TY_LE_SINH_CUU):
            self.nang_luong /= 2.0
            self.model.grid.place_agent(Cuu(self.model, self.nang_luong), self.pos)


# ============================================================
# 6. LỚP SÓI
# ============================================================

class Soi(DongVat):

    def bay_cua_minh(self):
        """Các Sói trong bán kính BAN_KINH_BAY_SOI (kể cả chính mình)."""
        bay = [self] + [
            a for a in self.model.grid.get_neighbors(
                self.pos, moore=True, include_center=True,
                radius=BAN_KINH_BAY_SOI)
            if isinstance(a, Soi) and a is not self
        ]
        return bay

    def cuu_nhin_thay(self, soi):
        cac_o = self.model.grid.get_neighborhood(
            soi.pos, moore=True, include_center=True,
            radius=self.model.tam_nhin_soi
        )
        return [
            o for o in cac_o
            if any(isinstance(t, Cuu)
                   for t in self.model.grid.get_cell_list_contents([o]))
        ]

    def tim_muc_tieu(self, bay):
        if self.model.che_do_soi == "bay" and len(bay) > 1:
            # Cả bầy chung mắt: con mồi nào gần bầy nhất thì cả bầy cùng đuổi.
            cac_o = set()
            for s in bay:
                cac_o.update(self.cuu_nhin_thay(s))
            if not cac_o:
                return None
            return min(
                sorted(cac_o),
                key=lambda o: min(kc_binh_phuong(s.pos, o) for s in bay)
            )
        cac_o = self.cuu_nhin_thay(self)
        if not cac_o:
            return None
        return min(cac_o, key=lambda o: kc_binh_phuong(self.pos, o))

    def step(self):
        if self.pos is None:
            return
        self.model.luot_soi += 1
        bay = self.bay_cua_minh() if self.model.che_do_soi == "bay" else [self]

        # Bước 1-2: Tìm mục tiêu và đuổi theo (Sói chạy được 8 hướng).
        muc_tieu = self.tim_muc_tieu(bay)
        if muc_tieu is not None:
            self.model.luot_truy_duoi += 1
        self.di_ve_phia(muc_tieu, moore=True)

        # Bước 3-4: Gặp Cừu cùng ô thì thử bắt.
        cuu_tai_o = [t for t in self.model.grid.get_cell_list_contents([self.pos])
                     if isinstance(t, Cuu)]
        if cuu_tai_o:
            self.model.soi_gap_cuu += 1
            if self.model.random.random() < TY_LE_BAT:
                self.model.random.choice(cuu_tai_o).chet()
                self.model.soi_an_cuu += 1
                if self.model.che_do_soi == "bay":
                    # Chia đều mồi cho cả bầy đang ở gần.
                    phan = NANG_LUONG_NHAN_KHI_AN_CUU / len(bay)
                    for s in bay:
                        if s.pos is not None:
                            s.nang_luong += phan
                else:
                    self.nang_luong += NANG_LUONG_NHAN_KHI_AN_CUU

        # Bước 5: Mất 1 năng lượng.
        self.tieu_hao_nang_luong()
        if self.pos is None:
            return
        # Bước 6: Sinh sản.
        if (self.nang_luong >= NANG_LUONG_SINH_SAN_SOI
                and self.model.random.random() < TY_LE_SINH_SOI):
            self.nang_luong /= 2.0
            self.model.grid.place_agent(Soi(self.model, self.nang_luong), self.pos)


# ============================================================
# 7. LỚP MÔ HÌNH HỆ SINH THÁI
# ============================================================

class HeSinhThai(mesa.Model):

    def __init__(self, so_cuu=SO_CUU, so_soi=SO_SOI,
                 tam_nhin_cuu=TAM_NHIN_CUU, tam_nhin_soi=TAM_NHIN_SOI,
                 che_do_cuu=CHE_DO_CUU, che_do_soi=CHE_DO_SOI, seed=SEED):
        super().__init__(rng=seed)

        self.grid = mesa.space.MultiGrid(RONG, CAO, torus=True)
        self.tam_nhin_cuu = tam_nhin_cuu
        self.tam_nhin_soi = tam_nhin_soi
        self.che_do_cuu = che_do_cuu
        self.che_do_soi = che_do_soi
        self.thoi_gian = 0

        # Biến thống kê.
        self.luot_cuu = 0
        self.luot_soi = 0
        self.cuu_an_co = 0
        self.soi_an_cuu = 0
        self.soi_gap_cuu = 0
        self.luot_truy_duoi = 0
        self.luot_cuu_chay = 0

        # Cỏ: 50% mọc xanh ban đầu, 50% đang chờ mọc.
        for x in range(RONG):
            for y in range(CAO):
                co = OCo(self)
                if self.random.random() >= 0.5:
                    co.da_moc = False
                    co.dem_moc = self.random.randint(1, THOI_GIAN_MOC_CO)
                self.grid.place_agent(co, (x, y))

        for _ in range(so_cuu):
            self.grid.place_agent(
                Cuu(self, NANG_LUONG_BD_CUU),
                (self.random.randrange(RONG), self.random.randrange(CAO)))
        for _ in range(so_soi):
            self.grid.place_agent(
                Soi(self, NANG_LUONG_BD_SOI),
                (self.random.randrange(RONG), self.random.randrange(CAO)))

        self.datacollector = mesa.DataCollector(model_reporters={
            "Cỏ xanh": lambda m: m.dem_co_xanh(),
            "Cừu": lambda m: m.dem_cuu(),
            "Sói": lambda m: m.dem_soi(),
            "Cừu đang chạy": lambda m: m.dem_cuu_chay(),
        })
        self.cap_nhat_canh_giac()
        self.datacollector.collect(self)

    def cap_nhat_canh_giac(self):
        """Xác định Cừu nào đang hoảng sợ.

        - Cừu thấy Sói trong bán kính TAM_NHIN_CUU_THAY_SOI thì hoảng.
        - Chế độ "dan": báo động lan sang mọi Cừu cùng đàn (cách nhau
          <= BAN_KINH_DAN_CUU ô, nối tiếp nhau), chúng chạy khỏi cùng con Sói đó.
        """
        cac_cuu = list(self.agents_by_type.get(Cuu, []))
        for c in cac_cuu:
            c.nguon_nguy = None
        hang_doi = []
        for c in cac_cuu:
            if c.pos is None:
                continue
            soi_gan = [
                a.pos for a in self.grid.get_neighbors(
                    c.pos, moore=True, include_center=True,
                    radius=TAM_NHIN_CUU_THAY_SOI)
                if isinstance(a, Soi)
            ]
            if soi_gan:
                c.nguon_nguy = min(soi_gan, key=lambda p: kc_binh_phuong(c.pos, p))
                hang_doi.append(c)
        if self.che_do_cuu != "dan":
            return
        while hang_doi:
            c = hang_doi.pop()
            for b in self.grid.get_neighbors(
                    c.pos, moore=True, include_center=True,
                    radius=BAN_KINH_DAN_CUU):
                if isinstance(b, Cuu) and b.nguon_nguy is None:
                    b.nguon_nguy = c.nguon_nguy
                    hang_doi.append(b)

    def dem_co_xanh(self):
        return sum(1 for co in self.agents_by_type.get(OCo, []) if co.da_moc)

    def dem_cuu(self):
        return len(self.agents_by_type.get(Cuu, []))

    def dem_soi(self):
        return len(self.agents_by_type.get(Soi, []))

    def dem_cuu_chay(self):
        return sum(1 for c in self.agents_by_type.get(Cuu, [])
                   if c.nguon_nguy is not None)

    def step(self):
        self.thoi_gian += 1
        # Bước 1: Cỏ mọc lại.
        self.agents_by_type[OCo].do("step")
        # Bước 2: Cừu quan sát Sói, báo động lan trong đàn.
        self.cap_nhat_canh_giac()
        # Bước 3: Cừu hành động (chạy trốn hoặc ăn cỏ).
        if Cuu in self.agents_by_type:
            self.agents_by_type[Cuu].shuffle_do("step")
        # Bước 4: Sói săn (một mình hoặc theo bầy).
        if Soi in self.agents_by_type:
            self.agents_by_type[Soi].shuffle_do("step")
        # Bước 5: Thu thập số liệu.
        self.cap_nhat_canh_giac()
        self.datacollector.collect(self)


# ============================================================
# 8. GIAO DIỆN MÔ PHỎNG
# ============================================================

TEN_CUU = {"rieng": "Cừu: chạy riêng lẻ", "dan": "Cừu: cả đàn chạy"}
TEN_SOI = {"don": "Sói: săn một mình", "bay": "Sói: săn theo bầy"}


class GiaoDien:
    def __init__(self):
        self.che_do_cuu = CHE_DO_CUU
        self.che_do_soi = CHE_DO_SOI
        self.model = HeSinhThai(che_do_cuu=self.che_do_cuu, che_do_soi=self.che_do_soi)
        self.dang_chay = False
        self.khoang_nghi = 250

        self.fig = plt.figure(figsize=(15.5, 8.5), facecolor="#F4F6F9")
        self.fig.suptitle(
            "MÔ PHỎNG HỆ SINH THÁI: CỎ - CỪU - SÓI (CHẠY THEO ĐÀN / SĂN THEO BẦY)",
            fontsize=15, fontweight="bold", color="#1F2937", y=0.985
        )

        self.ax_map = self.fig.add_axes([0.04, 0.14, 0.44, 0.75])
        self.ax_chart = self.fig.add_axes([0.54, 0.56, 0.42, 0.33])
        self.cmap_nen = ListedColormap(["#E6D5B8", "#7BC96F"])

        # Hàng nút điều khiển.
        self.ax_run = self.fig.add_axes([0.54, 0.455, 0.125, 0.045])
        self.ax_step = self.fig.add_axes([0.685, 0.455, 0.125, 0.045])
        self.ax_reset = self.fig.add_axes([0.83, 0.455, 0.13, 0.045])
        self.btn_run = Button(self.ax_run, "Run / Pause", color="#D1FAE5", hovercolor="#A7F3D0")
        self.btn_step = Button(self.ax_step, "Step (+1)", color="#DBEAFE", hovercolor="#BFDBFE")
        self.btn_reset = Button(self.ax_reset, "Reset", color="#FEE2E2", hovercolor="#FECACA")

        # Hàng nút chọn chế độ (áp dụng ngay và khi Reset).
        self.ax_cuu = self.fig.add_axes([0.54, 0.395, 0.205, 0.045])
        self.ax_soi = self.fig.add_axes([0.755, 0.395, 0.205, 0.045])
        self.btn_cuu = Button(self.ax_cuu, TEN_CUU[self.che_do_cuu], color="#FEF3C7", hovercolor="#FDE68A")
        self.btn_soi = Button(self.ax_soi, TEN_SOI[self.che_do_soi], color="#FECACA", hovercolor="#FCA5A5")

        for btn in (self.btn_run, self.btn_step, self.btn_reset, self.btn_cuu, self.btn_soi):
            btn.label.set_fontweight("bold")
            btn.label.set_color("#1F2937")

        self.btn_run.on_clicked(self.doi_trang_thai)
        self.btn_step.on_clicked(self.chay_mot_buoc)
        self.btn_reset.on_clicked(self.dat_lai)
        self.btn_cuu.on_clicked(self.doi_che_do_cuu)
        self.btn_soi.on_clicked(self.doi_che_do_soi)

        self.slider_speed = Slider(self.fig.add_axes([0.64, 0.345, 0.28, 0.020], facecolor="#E5E7EB"), "Tốc độ (ms) ", 50, 1000, valinit=250, valstep=50, color="#3B82F6")
        self.slider_cuu = Slider(self.fig.add_axes([0.64, 0.313, 0.28, 0.020], facecolor="#E5E7EB"), "Số Cừu      ", 20, 200, valinit=SO_CUU, valstep=5, color="#F59E0B")
        self.slider_soi = Slider(self.fig.add_axes([0.64, 0.281, 0.28, 0.020], facecolor="#E5E7EB"), "Số Sói      ", 2, 50, valinit=SO_SOI, valstep=1, color="#DC2626")
        self.slider_nhin_soi = Slider(self.fig.add_axes([0.64, 0.249, 0.28, 0.020], facecolor="#E5E7EB"), "Tầm nhìn Sói", 1, 8, valinit=TAM_NHIN_SOI, valstep=1, color="#6B7280")
        self.slider_nhin_cuu = Slider(self.fig.add_axes([0.64, 0.217, 0.28, 0.020], facecolor="#E5E7EB"), "Tầm nhìn Cừu", 1, 6, valinit=TAM_NHIN_CUU, valstep=1, color="#10B981")
        for sl in (self.slider_speed, self.slider_cuu, self.slider_soi, self.slider_nhin_soi, self.slider_nhin_cuu):
            sl.label.set_fontweight("bold")

        self.slider_speed.on_changed(self.doi_toc_do)
        self.slider_nhin_soi.on_changed(self.doi_tam_nhin_soi)
        self.slider_nhin_cuu.on_changed(self.doi_tam_nhin_cuu)

        self.text_thong_ke = self.fig.text(
            0.54, 0.03, "", fontsize=9.5,
            fontfamily=["Consolas", "Courier New", "monospace"],
            color="#111827", verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.7", facecolor="#FFFFFF",
                      edgecolor="#D1D5DB", linewidth=1.2)
        )

        self.animation = FuncAnimation(self.fig, self.cap_nhat,
                                       interval=self.khoang_nghi, cache_frame_data=False)
        self.ve_lai()

    def tao_nen_co(self):
        nen = np.zeros((CAO, RONG), dtype=int)
        for agent in self.model.agents_by_type[OCo]:
            if agent.pos is not None and agent.da_moc:
                x, y = agent.pos
                nen[y, x] = 1
        return nen

    def ve_ban_do(self):
        self.ax_map.clear()
        self.ax_map.imshow(self.tao_nen_co(), cmap=self.cmap_nen,
                           vmin=0, vmax=1, origin="lower")

        cac_cuu = [a for a in self.model.agents_by_type.get(Cuu, []) if a.pos is not None]
        yen = [a for a in cac_cuu if a.nguon_nguy is None]
        chay = [a for a in cac_cuu if a.nguon_nguy is not None]
        self.ax_map.scatter([a.pos[0] for a in yen], [a.pos[1] for a in yen],
                            c="#FFFFFF", edgecolors="#92400E",
                            marker="o", s=95, linewidths=1.3, zorder=3)
        self.ax_map.scatter([a.pos[0] for a in chay], [a.pos[1] for a in chay],
                            c="#F59E0B", edgecolors="#92400E",
                            marker="o", s=95, linewidths=1.3, zorder=3)

        soi = [a for a in self.model.agents_by_type.get(Soi, []) if a.pos is not None]
        self.ax_map.scatter([a.pos[0] for a in soi], [a.pos[1] for a in soi],
                            c="#DC2626", edgecolors="#111827",
                            marker="D", s=110, linewidths=1.2, zorder=4)

        self.ax_map.set_xlim(-0.5, RONG - 0.5)
        self.ax_map.set_ylim(-0.5, CAO - 0.5)
        self.ax_map.set_xticks(np.arange(-0.5, RONG, 1), minor=True)
        self.ax_map.set_yticks(np.arange(-0.5, CAO, 1), minor=True)
        self.ax_map.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=0.5, alpha=0.45)
        self.ax_map.set_xticks(range(0, RONG, 2))
        self.ax_map.set_yticks(range(0, CAO, 2))
        self.ax_map.tick_params(which="minor", bottom=False, left=False)

        self.ax_map.legend(
            handles=[
                Patch(facecolor="#7BC96F", edgecolor="#4D7C0F", label="Cỏ xanh"),
                Patch(facecolor="#E6D5B8", edgecolor="#A16207", label="Đất trống"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFFFFF", markeredgecolor="#92400E", markersize=8, label="Cừu"),
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#F59E0B", markeredgecolor="#92400E", markersize=8, label="Cừu đang chạy"),
                Line2D([0], [0], marker="D", color="w", markerfacecolor="#DC2626", markeredgecolor="#111827", markersize=7, label="Sói"),
            ],
            loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=5,
            frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB", fontsize=9
        )
        self.ax_map.set_title(
            f"Bản đồ — Bước {self.model.thoi_gian} · {TEN_CUU[self.model.che_do_cuu]} · {TEN_SOI[self.model.che_do_soi]}",
            fontsize=11, fontweight="bold", color="#1F2937", pad=8
        )

    def ve_bieu_do(self):
        self.ax_chart.clear()
        self.ax_chart.set_facecolor("#FFFFFF")
        df = self.model.datacollector.get_model_vars_dataframe()
        mau = {"Cỏ xanh": "#22C55E", "Cừu": "#F59E0B", "Sói": "#DC2626"}
        for ten in ("Cỏ xanh", "Cừu", "Sói"):
            self.ax_chart.plot(df.index, df[ten], label=ten, color=mau[ten], linewidth=2.2)
        self.ax_chart.set_title("Biến động số lượng sinh vật", fontsize=12,
                                fontweight="bold", color="#1F2937", pad=8)
        self.ax_chart.set_xlabel("Bước mô phỏng", fontsize=10, color="#374151")
        self.ax_chart.set_ylabel("Số lượng", fontsize=10, color="#374151")
        self.ax_chart.grid(True, linestyle="--", alpha=0.4)
        self.ax_chart.spines["top"].set_visible(False)
        self.ax_chart.spines["right"].set_visible(False)
        self.ax_chart.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB")

    def ve_thong_ke(self):
        m = self.model
        ty_le_an_co = (m.cuu_an_co / m.luot_cuu * 100) if m.luot_cuu else 0.0
        xs_bat_gap = (m.soi_an_cuu / m.soi_gap_cuu * 100) if m.soi_gap_cuu else 0.0
        xs_bat_duoi = (m.soi_an_cuu / m.luot_truy_duoi * 100) if m.luot_truy_duoi else 0.0
        ty_le_chay = (m.luot_cuu_chay / m.luot_cuu * 100) if m.luot_cuu else 0.0
        thong_tin = (
            f"Bước hiện tại : {m.thoi_gian:<6} | Cừu ăn cỏ        : {m.cuu_an_co:<6}\n"
            f"Cỏ xanh       : {m.dem_co_xanh():<6} | Sói bắt Cừu      : {m.soi_an_cuu:<6}\n"
            f"Số lượng Cừu  : {m.dem_cuu():<6} | Lượt Cừu chạy    : {m.luot_cuu_chay:<6}\n"
            f"Số lượng Sói  : {m.dem_soi():<6} | Tỷ lệ ăn cỏ/lượt : {ty_le_an_co:5.1f}%\n"
            f"Cừu đang chạy : {m.dem_cuu_chay():<6} | Tỷ lệ lượt chạy  : {ty_le_chay:5.1f}%\n"
            f"Bắt/gặp cùng ô: {xs_bat_gap:5.1f}% | Bắt/lượt đuổi    : {xs_bat_duoi:5.1f}%"
        )
        self.text_thong_ke.set_text(thong_tin)

    def ve_lai(self):
        self.ve_ban_do()
        self.ve_bieu_do()
        self.ve_thong_ke()
        self.fig.canvas.draw_idle()

    def cap_nhat(self, frame):
        if self.dang_chay:
            self.model.step()
            self.ve_lai()

    def doi_trang_thai(self, event):
        self.dang_chay = not self.dang_chay

    def chay_mot_buoc(self, event):
        self.dang_chay = False
        self.model.step()
        self.ve_lai()

    def dat_lai(self, event):
        self.dang_chay = False
        self.model = HeSinhThai(
            so_cuu=int(self.slider_cuu.val),
            so_soi=int(self.slider_soi.val),
            tam_nhin_cuu=int(self.slider_nhin_cuu.val),
            tam_nhin_soi=int(self.slider_nhin_soi.val),
            che_do_cuu=self.che_do_cuu,
            che_do_soi=self.che_do_soi,
        )
        self.ve_lai()

    def doi_che_do_cuu(self, event):
        self.che_do_cuu = "rieng" if self.che_do_cuu == "dan" else "dan"
        self.btn_cuu.label.set_text(TEN_CUU[self.che_do_cuu])
        self.dat_lai(event)

    def doi_che_do_soi(self, event):
        self.che_do_soi = "bay" if self.che_do_soi == "don" else "don"
        self.btn_soi.label.set_text(TEN_SOI[self.che_do_soi])
        self.dat_lai(event)

    def doi_tam_nhin_soi(self, value):
        self.model.tam_nhin_soi = int(value)

    def doi_tam_nhin_cuu(self, value):
        self.model.tam_nhin_cuu = int(value)

    def doi_toc_do(self, value):
        self.khoang_nghi = int(value)
        self.animation.event_source.interval = self.khoang_nghi
        if self.dang_chay:
            self.animation.event_source.stop()
            self.animation.event_source.start()

    def hien_thi(self):
        plt.show()


# ============================================================
# 9. CHẠY CHƯƠNG TRÌNH
# ============================================================

if __name__ == "__main__":
    GiaoDien().hien_thi()
