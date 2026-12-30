// sfnx_gui.cpp — Portable Optional Native C++17 / GTK3 Linux Desktop GUI for sFNX Race Server
// Standalone client (zero Electron/Node.js, zero libgtk-3-dev headers required).
// Links directly to system GTK3 .so ABI and compiles for Intel Ivy Bridge (Xeon E5 v2) & newer
// without emitting AVX2, FMA3, BMI2, or AVX-512 instructions.
//
// Usage:
//   sfnx-gui [--host 127.0.0.1] [--port 8099] [--model auto|<id>] [--title "..."] [--no-pin]
//   sfnx-gui --self-test
//   sfnx-gui --self-test-live [--host 127.0.0.1] [--port 8099]

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sstream>
#include <string>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "mini_json.hpp"

// -----------------------------------------------------------------------------
// Minimal GTK3 / GDK3 / GLib / GObject C ABI Forward Declarations
// (No libgtk-3-dev headers required; links directly to system libgtk-3.so.0)
// -----------------------------------------------------------------------------
extern "C" {
typedef int gboolean;
typedef unsigned int guint;
typedef unsigned int guint32;
typedef unsigned short guint16;
typedef unsigned char guint8;
typedef unsigned long gulong;
typedef void* gpointer;
typedef char gchar;
typedef int gint;
typedef long gssize;

typedef struct _GtkWidget GtkWidget;
typedef struct _GtkWindow GtkWindow;
typedef struct _GtkContainer GtkContainer;
typedef struct _GtkBox GtkBox;
typedef struct _GtkPaned GtkPaned;
typedef struct _GtkNotebook GtkNotebook;
typedef struct _GtkTextView GtkTextView;
typedef struct _GtkTextBuffer GtkTextBuffer;
typedef struct _GtkTextMark GtkTextMark;
typedef struct _GtkComboBoxText GtkComboBoxText;
typedef struct _GtkComboBox GtkComboBox;
typedef struct _GtkToggleButton GtkToggleButton;
typedef struct _GtkButton GtkButton;
typedef struct _GtkEntry GtkEntry;
typedef struct _GtkLabel GtkLabel;
typedef struct _GtkScrolledWindow GtkScrolledWindow;
typedef struct _GtkCssProvider GtkCssProvider;
typedef struct _GtkStyleProvider GtkStyleProvider;
typedef struct _GdkScreen GdkScreen;
typedef struct _GtkClipboard GtkClipboard;
typedef struct _GError GError;

struct GtkTextIter {
    gpointer dummy[16];
};

struct GdkEventKey {
    int type;
    void* window;
    signed char send_event;
    guint32 time;
    guint state;
    guint keyval;
    gint length;
    gchar* string;
    guint16 hardware_keycode;
    guint8 group;
    guint is_modifier : 1;
};

enum {
    GTK_WINDOW_TOPLEVEL = 0,
    GTK_ORIENTATION_HORIZONTAL = 0,
    GTK_ORIENTATION_VERTICAL = 1,
    GTK_WRAP_WORD_CHAR = 3,
    GTK_POLICY_AUTOMATIC = 1,
    GTK_POLICY_NEVER = 2,
    GTK_STYLE_PROVIDER_PRIORITY_APPLICATION = 600,
    GDK_SHIFT_MASK = 1 << 0,
    GDK_KEY_Return = 0xff0d,
    GDK_KEY_KP_Enter = 0xff8d
};

void gtk_init(int* argc, char*** argv);
void gtk_main(void);
void gtk_main_quit(void);

GtkWidget* gtk_window_new(int type);
void gtk_window_set_title(GtkWindow* window, const char* title);
void gtk_window_set_default_size(GtkWindow* window, int width, int height);
void gtk_window_get_size(GtkWindow* window, int* width, int* height);
void gtk_window_resize(GtkWindow* window, int width, int height);
void gtk_window_present(GtkWindow* window);
void gtk_window_set_keep_above(GtkWindow* window, gboolean setting);
void gtk_window_stick(GtkWindow* window);
void gtk_window_unstick(GtkWindow* window);
void gtk_window_set_role(GtkWindow* window, const char* role);
gboolean gtk_window_set_icon_from_file(GtkWindow* window, const char* filename, GError** error);

GtkWidget* gtk_box_new(int orientation, int spacing);
void gtk_box_pack_start(GtkBox* box, GtkWidget* child, gboolean expand, gboolean fill, guint padding);
void gtk_box_pack_end(GtkBox* box, GtkWidget* child, gboolean expand, gboolean fill, guint padding);

GtkWidget* gtk_paned_new(int orientation);
void gtk_paned_pack1(GtkPaned* paned, GtkWidget* child, gboolean resize, gboolean shrink);
void gtk_paned_pack2(GtkPaned* paned, GtkWidget* child, gboolean resize, gboolean shrink);
void gtk_paned_set_position(GtkPaned* paned, int position);

void gtk_container_add(GtkContainer* container, GtkWidget* widget);
void gtk_container_set_border_width(GtkContainer* container, guint border_width);

GtkWidget* gtk_notebook_new(void);
int gtk_notebook_append_page(GtkNotebook* notebook, GtkWidget* child, GtkWidget* tab_label);

GtkWidget* gtk_label_new(const char* str);
void gtk_label_set_text(GtkLabel* label, const char* str);
void gtk_label_set_xalign(GtkLabel* label, float xalign);

GtkWidget* gtk_button_new_with_label(const char* label);
void gtk_button_set_label(GtkButton* button, const char* label);

GtkWidget* gtk_entry_new(void);
const char* gtk_entry_get_text(GtkEntry* entry);
void gtk_entry_set_text(GtkEntry* entry, const char* text);
void gtk_entry_set_placeholder_text(GtkEntry* entry, const char* text);

GtkWidget* gtk_check_button_new_with_label(const char* label);
void gtk_toggle_button_set_active(GtkToggleButton* toggle_button, gboolean is_active);
gboolean gtk_toggle_button_get_active(GtkToggleButton* toggle_button);

GtkWidget* gtk_combo_box_text_new(void);
void gtk_combo_box_text_append(GtkComboBoxText* combo_box, const char* id, const char* text);
void gtk_combo_box_set_active(GtkComboBox* combo_box, int index_);
int gtk_combo_box_get_active(GtkComboBox* combo_box);

GtkWidget* gtk_scrolled_window_new(void* hadjustment, void* vadjustment);
void gtk_scrolled_window_set_policy(GtkScrolledWindow* scrolled_window, int hscrollbar_policy, int vscrollbar_policy);

GtkWidget* gtk_text_view_new(void);
void gtk_text_view_set_editable(GtkTextView* text_view, gboolean setting);
void gtk_text_view_set_cursor_visible(GtkTextView* text_view, gboolean setting);
void gtk_text_view_set_wrap_mode(GtkTextView* text_view, int wrap_mode);
void gtk_text_view_set_left_margin(GtkTextView* text_view, int left_margin);
void gtk_text_view_set_right_margin(GtkTextView* text_view, int right_margin);
void gtk_text_view_set_top_margin(GtkTextView* text_view, int top_margin);
void gtk_text_view_set_bottom_margin(GtkTextView* text_view, int bottom_margin);
GtkTextBuffer* gtk_text_view_get_buffer(GtkTextView* text_view);

void gtk_text_buffer_set_text(GtkTextBuffer* buffer, const char* text, int len);
void gtk_text_buffer_get_start_iter(GtkTextBuffer* buffer, GtkTextIter* iter);
void gtk_text_buffer_get_end_iter(GtkTextBuffer* buffer, GtkTextIter* iter);
char* gtk_text_buffer_get_text(GtkTextBuffer* buffer, const GtkTextIter* start, const GtkTextIter* end, gboolean include_hidden_chars);
void gtk_text_buffer_insert(GtkTextBuffer* buffer, GtkTextIter* iter, const char* text, int len);
void gtk_text_buffer_insert_markup(GtkTextBuffer* buffer, GtkTextIter* iter, const char* markup, int len);
GtkTextMark* gtk_text_buffer_create_mark(GtkTextBuffer* buffer, const char* mark_name, const GtkTextIter* where, gboolean left_gravity);
void gtk_text_buffer_move_mark(GtkTextBuffer* buffer, GtkTextMark* mark, const GtkTextIter* where);
void gtk_text_view_scroll_mark_onscreen(GtkTextView* text_view, GtkTextMark* mark);

void gtk_widget_show_all(GtkWidget* widget);
void gtk_widget_show(GtkWidget* widget);
void gtk_widget_hide(GtkWidget* widget);
gboolean gtk_widget_get_visible(GtkWidget* widget);
void gtk_widget_set_sensitive(GtkWidget* widget, gboolean sensitive);
void gtk_widget_set_size_request(GtkWidget* widget, int width, int height);
void gtk_widget_set_tooltip_text(GtkWidget* widget, const char* text);
void gtk_widget_grab_focus(GtkWidget* widget);
void* gtk_widget_get_style_context(GtkWidget* widget);
void gtk_style_context_add_class(void* context, const char* class_name);
void gtk_style_context_remove_class(void* context, const char* class_name);

GtkCssProvider* gtk_css_provider_new(void);
gboolean gtk_css_provider_load_from_data(GtkCssProvider* css_provider, const char* data, gssize length, GError** error);
GdkScreen* gdk_screen_get_default(void);
void gtk_style_context_add_provider_for_screen(GdkScreen* screen, GtkStyleProvider* provider, guint priority);

void* gdk_atom_intern_static_string(const char* atom_name);
GtkClipboard* gtk_clipboard_get(void* selection);
void gtk_clipboard_set_text(GtkClipboard* clipboard, const char* text, int len);

gulong g_signal_connect_data(gpointer instance, const char* detailed_signal, void* c_handler, gpointer data, void* destroy_data, int connect_flags);
guint g_idle_add(gboolean (*function)(gpointer data), gpointer data);
guint g_timeout_add(guint interval, gboolean (*function)(gpointer data), gpointer data);
char* g_markup_escape_text(const char* text, gssize length);
void g_free(gpointer mem);
void g_set_prgname(const char* prgname);
void g_set_application_name(const char* application_name);
} // extern "C"

// -----------------------------------------------------------------------------
// Styling & Quick Guide
// -----------------------------------------------------------------------------
static const char* kRaceCss = R"CSS(
window.race-light {
    background-color: #E3F2FD;
    color: #0D1B2A;
}
window.race-dark {
    background-color: #151B26;
    color: #E6EDF3;
}
.header-strip {
    background-color: #0D253F;
    color: #B3E5FC;
    padding: 4px 8px;
    border-bottom: 2px solid #00B0FF;
}
.mode-strip {
    background-color: #102D4B;
    color: #CFD8DC;
    padding: 3px 8px;
    border-bottom: 1px solid #0277BD;
}
.race-light textview, .race-light textview text {
    background-color: #F7FBFF;
    color: #10202E;
    font-family: "Ubuntu", "Sans", sans-serif;
    font-size: 11pt;
}
.race-dark textview, .race-dark textview text {
    background-color: #1E2636;
    color: #E6EDF3;
    font-family: "Ubuntu", "Sans", sans-serif;
    font-size: 11pt;
}
.guide-view, .guide-view text {
    font-family: "Ubuntu Mono", "Monospace", monospace;
    font-size: 10pt;
}
.status-strip {
    background-color: #091926;
    color: #69F0AE;
    padding: 3px 8px;
    font-family: "Ubuntu Mono", monospace;
    font-size: 9.5pt;
}
button {
    padding: 2px 7px;
    font-size: 9.5pt;
}
)CSS";

static const char* kQuickGuide = R"GUIDE(⚡ sFNX PASCAL GP102 RACE — PORTABLE LINUX GTK3 GUI
═══════════════════════════════════════════════════════════════
1. PURE RACE ARCHITECTURE (ZERO EXTERNAL DEPENDENCIES)
───────────────────────────────────────────────────────────────
• Connects directly via loopback/TCP socket to any OpenAI-compatible
  sFNX front.server instance (default: http://127.0.0.1:8099).
• Zero Electron, zero Node.js, zero external knowledge-base hooks,
  and zero libgtk-3-dev headers required at compile time.
• Compiled strictly for Intel Ivy Bridge (Xeon E5 v2) and newer
  CPUs (AVX1 + SSE4.2 + F16C; NO AVX2, FMA3, BMI2, or AVX-512).

2. MULTI-GPU TENSOR PARALLELISM & CONCURRENT CLIENTS
───────────────────────────────────────────────────────────────
• GP102 Hardware Support (sm_61 __dp4a, zero Tensor Cores):
  - 2x Quadro P6000 / 2x Tesla P40 (48 GB): Pure Q8_0 (160-209 tok/s) or
    Pascal Q4_K (165-234 tok/s, +15 GiB VRAM freed) + DFlash2 + 131K ctx.
  - 2x GTX 1080 Ti (11 GB): Q4_K + FNX_ARENA=1 ExpertCache (8.5-9.0 GiB
    used per card, ~2.0-2.5 GiB headroom, 32K ctx + DFlash2).
  - 4x GTX 1080 Ti / Titan Xp / P6000 / P40: Build with FNX_NCARD=4 for Q8_0.
  - 8x GP102 cards: Build with FNX_NCARD=8.

• Multi-Client Browser + Desktop + API Concurrency:
  - Browser Chat UI : http://<host>:<port>/
  - Live Monitor UI : http://<host>:<port>/monitor  (or /api-monitor)
  - Solo Peak Speed : --dflash2 --batch 1 (up to 160-234 tok/s;
                      simultaneous clients queue with KV cache reuse)
  - Parallel Users  : Omit --dflash2 and set --batch 2..8 (up to 8
                      concurrent users decoding simultaneously!)

3. PULL-DOWN MODE MENU (CPU vs GPU VISION & 1080 Ti PROFILES)
───────────────────────────────────────────────────────────────
• Use the "Mode:" pull-down + "⚡ Apply" bar to switch local server
  profiles (restarts the local sFNX server cleanly):
  - 2x 24GB · Vision GPU   : 10x-17x faster encode (1,238 MiB GPU 0 VRAM)
  - 2x 24GB · Vision CPU   : 0 MiB VRAM (12 CPU threads)
  - 2x 1080 Ti · Vision CPU: 0 VRAM, ~6,154 VRAM experts (~2.3G free)
  - 2x 1080 Ti · Vision GPU: 10x-17x fast encode, trades ~726 MiB/card
                             (~880 fewer hot VRAM experts in cache)
  - Text Only / Stop Server: Maximum headroom or free all VRAM.

4. SHORTCUTS & CLI OPTIONS
───────────────────────────────────────────────────────────────
• Enter        : Send prompt
• Shift+Enter  : Insert newline
• CLI flags    : sfnx-gui [--host 127.0.0.1] [--port 8099]
                          [--model auto|<id>] [--title "..."]
                          [--icon <path>] [--ctl <script>]
                          [--bus-file <path>] [--no-pin]
                          [--api-key <key>]
• Local notes  : Saved in ~/.local/share/sfnx-gui/ (or $XDG_DATA_HOME)

5. LIVE AGENT BUS SIDECAR & POP-OUT VIEWER
───────────────────────────────────────────────────────────────
• Click 📡 Sidecar in the header strip to toggle the inline split pane
  streaming 2-way agent/harness traffic (Antigravity <-> Q4R, OpenCode,
  Hermes, Bob) from z420_agent_bus/bus.jsonl with O(1) stat() polling.
• Click 🪟 Pop Out to open an independent resizable viewer window
  (ideal for a second monitor; closing hides instead of quitting).
• Filter by 2-Way (q4r/antigravity), Latest 15, or All Messages, and
  use the bottom composer to post flock-safe messages onto the Bus.
• Override bus path via --bus-file PATH or SFNX_AGENT_BUS_PATH.
)GUIDE";

// -----------------------------------------------------------------------------
// Config & State
// -----------------------------------------------------------------------------
struct GuiConfig {
    std::string host = "127.0.0.1";
    int port = 8099;
    std::string model = "auto";
    std::string title = "⚡ Qwen4-35B GP102 Race";
    std::string icon_path;
    std::string ctl_script;
    std::string api_key;
    std::string bus_file;
    bool start_pinned = true;
};

struct BusEnvelope {
    long long seq = 0;
    std::string ts;
    std::string from;
    std::string to;
    std::string kind;
    std::string thread_id;
    std::string sender_model;
    std::string body;
};

struct BusPaneWidgets {
    GtkWidget* root_box     = nullptr;
    GtkWidget* header_label = nullptr;
    GtkWidget* filter_combo = nullptr;
    GtkWidget* text_view    = nullptr;
    GtkTextBuffer* text_buf = nullptr;
    GtkTextMark* end_mark   = nullptr;
    GtkWidget* post_entry   = nullptr;
};

struct ChatMessage {
    std::string role;
    std::string content;
};

struct HealthInfo {
    bool ready = false;
    bool loaded = true;
    bool images = false;
    std::string model;
    long long max_context = 0;
};

struct ServerModeOption {
    const char* id;
    const char* label;
    bool is_stop;
};

static constexpr ServerModeOption kServerModes[] = {
    {"p6000-vision-gpu",  "2x 24GB · Vision GPU (10x Fast, 1.2G VRAM)",   false},
    {"p6000-vision-cpu",  "2x 24GB · Vision CPU (0 VRAM)",                 false},
    {"p6000-text",        "2x 24GB · Text Only (131K)",                    false},
    {"1080ti-vision-cpu", "2x 1080 Ti · Vision CPU (0 VRAM, 32K)",         false},
    {"1080ti-vision-gpu", "2x 1080 Ti · Vision GPU (10x Fast, -0.7G/gpu)", false},
    {"1080ti-text",       "2x 1080 Ti · Text Only (32K)",                  false},
    {"stop",              "⏹ Stop Server (Free All VRAM)",                true},
};
static constexpr int kNumServerModes = static_cast<int>(sizeof(kServerModes) / sizeof(kServerModes[0]));

struct AppState {
    GuiConfig cfg;

    GtkWidget* window           = nullptr;
    GtkWidget* main_paned       = nullptr;
    GtkWidget* effort_combo     = nullptr;
    GtkWidget* show_think_check = nullptr;
    GtkWidget* sidecar_btn      = nullptr;
    GtkWidget* popout_btn       = nullptr;
    GtkWidget* pin_btn          = nullptr;
    GtkWidget* theme_btn        = nullptr;
    GtkWidget* mode_combo       = nullptr;
    GtkWidget* apply_mode_btn   = nullptr;
    GtkWidget* chat_view        = nullptr;
    GtkTextBuffer* chat_buf     = nullptr;
    GtkTextMark* end_mark       = nullptr;
    GtkWidget* input_view       = nullptr;
    GtkTextBuffer* input_buf    = nullptr;
    GtkWidget* send_btn         = nullptr;
    GtkWidget* stop_btn         = nullptr;
    GtkWidget* sys_view         = nullptr;
    GtkTextBuffer* sys_buf      = nullptr;
    GtkWidget* status_label     = nullptr;

    BusPaneWidgets sidecar;
    BusPaneWidgets popout;
    GtkWidget* popout_win       = nullptr;
    bool sidecar_visible        = false;
    int saved_compact_w         = 660;
    int saved_compact_h         = 690;

    std::string resolved_ctl;
    bool pinned                 = true;
    bool dark_theme             = false;
    std::atomic<bool> generating{false};
    std::atomic<bool> cancel_gen{false};
    std::atomic<bool> switching{false};

    std::mutex mu;
    std::vector<ChatMessage> history;
    size_t history_window_start = 0;
    std::string last_reply;
    std::string detected_model;
    long long detected_ctx      = 0;
    std::string last_speed_str  = "Ready";

    std::vector<BusEnvelope> bus_msgs;
    time_t bus_last_mtime       = 0;
    off_t bus_last_size         = -1;
    bool bus_ever_loaded        = false;
};

static AppState g_app;

// -----------------------------------------------------------------------------
// Portable XDG Data Directory & Helpers
// -----------------------------------------------------------------------------
static std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static std::string trim_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

static std::string xdg_data_dir() {
    if (const char* xdg = std::getenv("XDG_DATA_HOME"); xdg && xdg[0] != '\0') {
        return std::string(xdg) + "/sfnx-gui";
    }
    const char* home = std::getenv("HOME");
    std::string base = (home && home[0] != '\0') ? std::string(home) : "/tmp";
    return base + "/.local/share/sfnx-gui";
}

static void ensure_dir_recursive(const std::string& dir) {
    size_t slash = dir.find('/', 1);
    while (slash != std::string::npos) {
        mkdir(dir.substr(0, slash).c_str(), 0755);
        slash = dir.find('/', slash + 1);
    }
    mkdir(dir.c_str(), 0755);
}

static std::string system_prompt_path() { return xdg_data_dir() + "/system_prompt.txt"; }
static std::string history_path() { return xdg_data_dir() + "/chat_history.jsonl"; }

static const char* kDefaultSysPrompt =
    "You are a helpful, accurate, and concise AI engineering assistant running locally on sFNX.";

static std::string load_system_prompt() {
    std::string dir = xdg_data_dir();
    ensure_dir_recursive(dir);
    std::ifstream in(system_prompt_path());
    if (!in.good()) {
        std::ofstream seed(system_prompt_path(), std::ios::trunc);
        seed << kDefaultSysPrompt << "\n";
        return kDefaultSysPrompt;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string out = trim_ws(ss.str());
    return out.empty() ? std::string(kDefaultSysPrompt) : out;
}

static void save_system_prompt(const std::string& text) {
    ensure_dir_recursive(xdg_data_dir());
    std::ofstream out(system_prompt_path(), std::ios::trunc);
    out << text;
}

static std::string current_timestamp() {
    std::time_t now = std::time(nullptr);
    struct tm tm_now{};
    localtime_r(&now, &tm_now);
    char buf[64];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M", &tm_now);
    return buf;
}

static void append_history_jsonl(const std::string& role, const std::string& content) {
    ensure_dir_recursive(xdg_data_dir());
    std::ofstream out(history_path(), std::ios::app);
    out << "{\"ts\":\"" << current_timestamp() << "\",\"role\":\"" << mjson::escape_string(role)
        << "\",\"content\":\"" << mjson::escape_string(content) << "\"}\n";
}

static std::string strip_leaked_think_blocks(const std::string& text) {
    std::string work = text;
    size_t pos = 0;
    while (true) {
        size_t o = work.find("<think>", pos);
        if (o == std::string::npos) break;
        if (o > 0 && (work[o - 1] == '`' || work[o - 1] == '"' || work[o - 1] == '\'')) {
            pos = o + 7;
            continue;
        }
        size_t c = work.find("</think>", o + 7);
        if (c == std::string::npos) break;
        work.erase(o, (c + 8) - o);
        pos = o;
    }
    return trim_ws(work);
}

static std::vector<ChatMessage> load_recent_history(size_t max_msgs = 12) {
    ensure_dir_recursive(xdg_data_dir());
    std::ifstream in(history_path());
    std::vector<ChatMessage> all;
    std::string line;
    while (std::getline(in, line)) {
        mjson::Value root;
        if (mjson::parse(line, root) && root.is_object()) {
            std::string role = root.get("role") ? root.get("role")->as_string() : "";
            std::string content = root.get("content") ? root.get("content")->as_string() : "";
            if (!role.empty() && !content.empty()) {
                all.push_back({role, content});
            }
        }
    }
    if (all.size() > max_msgs) {
        all.erase(all.begin(), all.end() - static_cast<ptrdiff_t>(max_msgs));
    }
    return all;
}

// -----------------------------------------------------------------------------
// Socket, Health Probe & Multi-GPU Telemetry
// -----------------------------------------------------------------------------
static int connect_host_port(const std::string& host, int port, int timeout_ms) {
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    std::string port_s = std::to_string(port);
    if (getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
        return -1;
    }
    int fd = -1;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        fd = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}

static bool parse_health_json(const std::string& body, HealthInfo& hi) {
    mjson::Value root;
    if (!mjson::parse(trim_ws(body), root) || !root.is_object()) return false;
    if (const auto* m = root.get("model"); m && m->is_string()) hi.model = m->str_val;
    if (const auto* c = root.get("max_context"); c && c->is_number()) hi.max_context = c->as_int(0);
    if (const auto* im = root.get("images"); im && im->is_bool()) hi.images = im->as_bool(false);
    if (const auto* ld = root.get("loaded"); ld && ld->is_bool()) hi.loaded = ld->as_bool(true);
    return true;
}

static HealthInfo probe_server_health(const std::string& host, int port) {
    HealthInfo hi;
    int fd = connect_host_port(host, port, 1200);
    if (fd < 0) return hi;

    std::ostringstream req;
    req << "GET /health HTTP/1.1\r\nHost: " << host << ":" << port << "\r\nConnection: close\r\n\r\n";
    std::string rstr = req.str();
    if (send(fd, rstr.data(), rstr.size(), MSG_NOSIGNAL) <= 0) {
        close(fd);
        return hi;
    }
    std::string rx;
    char buf[1024];
    for (;;) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        rx.append(buf, static_cast<size_t>(n));
        if (rx.size() > 16384) break;
    }
    close(fd);
    size_t hend = rx.find("\r\n\r\n");
    if (hend == std::string::npos) return hi;
    std::string hdrs = rx.substr(0, hend);
    if (hdrs.find(" 200 ") == std::string::npos) return hi;
    hi.ready = true;
    parse_health_json(rx.substr(hend + 4), hi);
    return hi;
}

static std::string read_cpu_temp() {
    DIR* dir = opendir("/sys/class/hwmon");
    if (!dir) return "";
    struct dirent* ent;
    while ((ent = readdir(dir)) != nullptr) {
        if (ent->d_name[0] == '.') continue;
        std::string base = std::string("/sys/class/hwmon/") + ent->d_name;
        std::ifstream nf(base + "/name");
        std::string name;
        if (nf >> name && (name == "coretemp" || name == "k10temp")) {
            std::ifstream tf(base + "/temp1_input");
            long mdeg = 0;
            if (tf >> mdeg) {
                closedir(dir);
                return std::to_string((mdeg + 500) / 1000) + "°C";
            }
        }
    }
    closedir(dir);
    return "";
}

static std::string read_multi_gpu_telemetry() {
    FILE* fp = popen(
        "nvidia-smi --query-gpu=memory.used,temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null",
        "r");
    if (!fp) return "GPU: n/a";
    char buf[160];
    std::string out;
    int idx = 0;
    while (fgets(buf, sizeof(buf), fp)) {
        int mem = 0, temp = 0;
        double watts = 0.0;
        if (std::sscanf(buf, "%d, %d, %lf", &mem, &temp, &watts) >= 2) {
            char tmp[80];
            if (idx < 4) {
                std::snprintf(tmp, sizeof(tmp), "G%d:%dM(%d°C,%.0fW)", idx, mem, temp, watts);
            } else {
                std::snprintf(tmp, sizeof(tmp), "G%d:%dM(%d°C)", idx, mem, temp);
            }
            if (!out.empty()) out += " ";
            out += tmp;
            ++idx;
        }
    }
    pclose(fp);
    return out.empty() ? "GPU: n/a" : out;
}

static void run_ui(std::function<void()> fn) {
    auto* heap_fn = new std::function<void()>(std::move(fn));
    g_idle_add(
        +[](gpointer data) -> gboolean {
            auto* f = static_cast<std::function<void()>*>(data);
            (*f)();
            delete f;
            return 0;
        },
        heap_fn);
}

static void append_chat_markup(const std::string& markup) {
    if (!g_app.chat_buf) return;
    GtkTextIter end;
    gtk_text_buffer_get_end_iter(g_app.chat_buf, &end);
    gtk_text_buffer_insert_markup(g_app.chat_buf, &end, markup.c_str(), -1);
    gtk_text_buffer_get_end_iter(g_app.chat_buf, &end);
    gtk_text_buffer_move_mark(g_app.chat_buf, g_app.end_mark, &end);
    gtk_text_view_scroll_mark_onscreen(reinterpret_cast<GtkTextView*>(g_app.chat_view), g_app.end_mark);
}

static void append_chat_plain(const std::string& text) {
    if (!g_app.chat_buf) return;
    GtkTextIter end;
    gtk_text_buffer_get_end_iter(g_app.chat_buf, &end);
    gtk_text_buffer_insert(g_app.chat_buf, &end, text.c_str(), -1);
    gtk_text_buffer_get_end_iter(g_app.chat_buf, &end);
    gtk_text_buffer_move_mark(g_app.chat_buf, g_app.end_mark, &end);
    gtk_text_view_scroll_mark_onscreen(reinterpret_cast<GtkTextView*>(g_app.chat_view), g_app.end_mark);
}

// -----------------------------------------------------------------------------
// OpenAI SSE Streaming Client (Direct POSIX Socket — Immune to HTTP_PROXY)
// -----------------------------------------------------------------------------
struct StreamResult {
    bool http_ok = false;
    std::string error_msg;
    std::string content;
    std::string reasoning;
    double tg_tps = 0.0;
    double pp_tps = 0.0;
    long long completion_tokens = 0;
    long long reasoning_tokens = 0;
};

static bool parse_sse_line(
    const std::string& data,
    StreamResult& res,
    std::string& c_out,
    std::string& r_out
) {
    c_out.clear();
    r_out.clear();
    mjson::Value root;
    if (!mjson::parse(data, root) || !root.is_object()) return false;
    if (const auto* err = root.get("error")) {
        res.error_msg = err->get("message") ? err->get("message")->as_string("Server error") : "Server error";
        return false;
    }
    if (const auto* t = root.get("timings")) {
        if (const auto* p = t->get("prompt_per_second"); p && p->as_double() > 0.0) res.pp_tps = p->as_double();
        if (const auto* g = t->get("predicted_per_second"); g && g->as_double() > 0.0) res.tg_tps = g->as_double();
    }
    if (const auto* u = root.get("usage")) {
        if (const auto* ct = u->get("completion_tokens"); ct && ct->as_int() > 0) res.completion_tokens = ct->as_int();
        if (const auto* rt = u->get("reasoning_tokens"); rt && rt->as_int() > 0) res.reasoning_tokens = rt->as_int();
    }
    const auto* ch = root.get("choices");
    if (!ch || !ch->is_array() || ch->arr_val.empty()) return true;
    const auto* d = ch->arr_val[0].get("delta");
    if (!d || !d->is_object()) return true;
    if (const auto* rc = d->get("reasoning_content"); rc && rc->is_string()) r_out = rc->str_val;
    if (const auto* c = d->get("content"); c && c->is_string()) c_out = c->str_val;
    return true;
}

static StreamResult post_chat_stream(
    const GuiConfig& cfg,
    const std::string& payload,
    const std::function<void(const std::string&)>& on_rc,
    const std::function<void(const std::string&)>& on_content
) {
    StreamResult res;
    auto t0 = std::chrono::steady_clock::now();

    int sock = connect_host_port(cfg.host, cfg.port, 10000);
    if (sock < 0) {
        res.error_msg = "[Could not connect to " + cfg.host + ":" + std::to_string(cfg.port) + "]";
        return res;
    }

    std::ostringstream req;
    req << "POST /v1/chat/completions HTTP/1.1\r\n"
        << "Host: " << cfg.host << ":" << cfg.port << "\r\n"
        << "Content-Type: application/json\r\n";
    if (!cfg.api_key.empty()) {
        req << "Authorization: Bearer " << cfg.api_key << "\r\n";
    }
    req << "Content-Length: " << payload.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << payload;
    std::string req_str = req.str();
    size_t sent = 0;
    while (sent < req_str.size()) {
        ssize_t w = send(sock, req_str.data() + sent, req_str.size() - sent, MSG_NOSIGNAL);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
            close(sock);
            res.error_msg = "[Socket send failed]";
            return res;
        }
        sent += static_cast<size_t>(w);
    }

    std::string raw_rx, sse_buf;
    bool headers_parsed = false;
    bool chunked = false;
    bool done = false;
    size_t scan = 0;
    char buf[4096];

    auto process_sse = [&](const std::string& chunk) {
        sse_buf += chunk;
        size_t nl;
        while ((nl = sse_buf.find('\n')) != std::string::npos) {
            std::string line = sse_buf.substr(0, nl);
            sse_buf.erase(0, nl + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.compare(0, 6, "data: ") != 0) continue;
            std::string data = line.substr(6);
            if (data == "[DONE]") { done = true; return; }
            std::string c, r;
            if (!parse_sse_line(data, res, c, r) && !res.error_msg.empty()) {
                res.http_ok = false;
                done = true;
                return;
            }
            if (!r.empty()) { res.reasoning += r; if (on_rc) on_rc(r); }
            if (!c.empty()) { res.content += c; if (on_content) on_content(c); }
        }
    };

    while (!g_app.cancel_gen.load() && !done) {
        struct pollfd pfd{sock, POLLIN, 0};
        int pr = poll(&pfd, 1, 150);
        if (pr == 0) continue;
        if (pr < 0) { if (errno == EINTR) continue; break; }
        ssize_t n = recv(sock, buf, sizeof(buf), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        raw_rx.append(buf, static_cast<size_t>(n));

        if (!headers_parsed) {
            size_t hend = raw_rx.find("\r\n\r\n");
            if (hend == std::string::npos) continue;
            headers_parsed = true;
            std::string hdrs = raw_rx.substr(0, hend);
            if (hdrs.find(" 200 ") == std::string::npos) {
                res.error_msg = "[HTTP error: " + hdrs.substr(0, hdrs.find('\r')) + "]";
                close(sock);
                return res;
            }
            res.http_ok = true;
            chunked = (to_lower_ascii(hdrs).find("transfer-encoding: chunked") != std::string::npos);
            scan = hend + 4;
        }

        if (headers_parsed) {
            if (!chunked) {
                if (scan < raw_rx.size()) {
                    process_sse(raw_rx.substr(scan));
                    scan = raw_rx.size();
                }
            } else {
                while (scan < raw_rx.size()) {
                    size_t lend = raw_rx.find("\r\n", scan);
                    if (lend == std::string::npos) break;
                    std::string hex = raw_rx.substr(scan, lend - scan);
                    size_t semi = hex.find(';');
                    if (semi != std::string::npos) hex.resize(semi);
                    char* ep = nullptr;
                    unsigned long csz = std::strtoul(hex.c_str(), &ep, 16);
                    if (ep == hex.c_str()) break;
                    if (csz == 0) {
                        if (raw_rx.size() >= lend + 4) { done = true; scan = raw_rx.size(); }
                        break;
                    }
                    size_t dstart = lend + 2;
                    if (raw_rx.size() < dstart + csz + 2) break;
                    process_sse(raw_rx.substr(dstart, csz));
                    scan = dstart + csz + 2;
                }
            }
        }
    }
    close(sock);

    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (res.tg_tps <= 0.0 && res.completion_tokens > 0 && elapsed_s > 0.05) {
        res.tg_tps = static_cast<double>(res.completion_tokens) / elapsed_s;
    }
    return res;
}

// -----------------------------------------------------------------------------
// Effort Profiles & Chat Worker
// -----------------------------------------------------------------------------
struct EffortProfile {
    const char* effort;
    int think_budget;
    int max_tokens;
    double temperature;
    double presence_penalty;
    bool enable_thinking;
};

static EffortProfile get_effort_profile(int idx) {
    switch (idx) {
        case 1: return {"high",   32768, 40960, 0.6, 1.0, true};
        case 2: return {"medium", 16384, 24576, 0.6, 1.0, true};
        case 3: return {"low",     4096,  8192, 0.6, 0.8, true};
        case 4: return {"none",       0,  8192, 0.4, 0.3, false};
        default: return {"auto",  32768, 32768, 0.6, 1.0, true};
    }
}

static void stream_chat_worker(std::string prompt, int effort_idx, bool show_think) {
    append_history_jsonl("user", prompt);

    std::string sys_prompt = load_system_prompt();
    std::string model_name;
    std::string msgs_json = std::string("{\"role\":\"system\",\"content\":\"") +
                            mjson::escape_string(sys_prompt) + "\"}";
    {
        std::lock_guard<std::mutex> lk(g_app.mu);
        model_name = (g_app.cfg.model != "auto" && !g_app.cfg.model.empty())
                         ? g_app.cfg.model
                         : (!g_app.detected_model.empty() ? g_app.detected_model : "sfnx");
        g_app.history.push_back({"user", prompt});
        if (g_app.history.size() > g_app.history_window_start &&
            (g_app.history.size() - g_app.history_window_start) > 20) {
            g_app.history_window_start = g_app.history.size() - 10;
            if (g_app.history_window_start < g_app.history.size() &&
                g_app.history[g_app.history_window_start].role != "user" &&
                g_app.history_window_start + 1 < g_app.history.size()) {
                ++g_app.history_window_start;
            }
        }
        for (size_t i = g_app.history_window_start; i < g_app.history.size(); ++i) {
            msgs_json += ",{\"role\":\"" + g_app.history[i].role +
                         "\",\"content\":\"" + mjson::escape_string(g_app.history[i].content) + "\"}";
        }
    }

    EffortProfile ep = get_effort_profile(effort_idx);
    std::ostringstream body;
    body << "{\"model\":\"" << mjson::escape_string(model_name) << "\",\"stream\":true,"
         << "\"max_tokens\":" << ep.max_tokens << ","
         << "\"temperature\":" << ep.temperature << ","
         << "\"think_temperature\":" << ep.temperature << ","
         << "\"top_p\":0.95,\"top_k\":20,\"presence_penalty\":" << ep.presence_penalty << ",";
    if (!ep.enable_thinking) {
        body << "\"reasoning_effort\":\"none\",\"chat_template_kwargs\":{\"enable_thinking\":false},";
    } else {
        body << "\"reasoning_effort\":\"" << ep.effort << "\",\"thinking_budget_tokens\":" << ep.think_budget << ",";
    }
    body << "\"messages\":[" << msgs_json << "]}";

    run_ui([]() { append_chat_markup("<b>Assistant:</b> "); });

    bool in_think = false;
    size_t silent_think_chars = 0;
    bool silent_badge_emitted = false;

    auto on_rc = [&](const std::string& rc) {
        if (!show_think) {
            silent_think_chars += rc.size();
            return;
        }
        bool first = !in_think;
        in_think = true;
        run_ui([rc, first]() {
            if (first) append_chat_markup("\n<span foreground=\"#607D8B\" size=\"small\"><i>[Thinking] </i></span>");
            char* esc = g_markup_escape_text(rc.c_str(), -1);
            append_chat_markup(std::string("<span foreground=\"#607D8B\" size=\"small\"><i>") + esc + "</i></span>");
            g_free(esc);
        });
    };

    auto on_content = [&](const std::string& c) {
        bool close_th = in_think;
        in_think = false;
        size_t sc = 0;
        if (!show_think && silent_think_chars > 0 && !silent_badge_emitted) {
            sc = silent_think_chars;
            silent_badge_emitted = true;
        }
        run_ui([c, close_th, sc]() {
            if (close_th) {
                append_chat_markup("<span foreground=\"#607D8B\" size=\"small\"><i> [/Thinking]</i></span>\n");
            } else if (sc > 0) {
                append_chat_markup("<span foreground=\"#607D8B\" size=\"small\"><i>[🧠 Reasoned silently: " +
                                   std::to_string(sc) + " chars]</i></span>\n");
            }
            append_chat_plain(c);
        });
    };

    StreamResult res = post_chat_stream(g_app.cfg, body.str(), on_rc, on_content);

    if (in_think) {
        run_ui([]() {
            append_chat_markup("<span foreground=\"#607D8B\" size=\"small\"><i> [/Thinking]</i></span>\n");
        });
    }

    if (!res.http_ok) {
        std::string err = res.error_msg.empty() ? "[Inference request failed]" : res.error_msg;
        run_ui([err]() {
            char* esc = g_markup_escape_text(err.c_str(), -1);
            append_chat_markup(std::string("\n<span foreground=\"#C62828\">") + esc + "</span>\n\n");
            g_free(esc);
            gtk_widget_set_sensitive(g_app.send_btn, 1);
            gtk_widget_set_sensitive(g_app.stop_btn, 0);
            g_app.generating.store(false);
        });
        return;
    }

    std::string clean_reply = strip_leaked_think_blocks(res.content);
    if (!clean_reply.empty()) {
        append_history_jsonl("assistant", clean_reply);
        std::lock_guard<std::mutex> lk(g_app.mu);
        g_app.history.push_back({"assistant", clean_reply});
        g_app.last_reply = clean_reply;
        if (res.tg_tps > 0.0) {
            char sbuf[128];
            if (res.pp_tps > 0.0) std::snprintf(sbuf, sizeof(sbuf), "⚡ %.1f t/s | PP %.0f t/s", res.tg_tps, res.pp_tps);
            else std::snprintf(sbuf, sizeof(sbuf), "⚡ %.1f t/s", res.tg_tps);
            g_app.last_speed_str = sbuf;
        }
    }

    run_ui([res]() {
        if (res.tg_tps > 0.0) {
            char tag[160];
            if (res.reasoning_tokens > 0) {
                std::snprintf(tag, sizeof(tag),
                              "\n<span foreground=\"#2E7D32\" size=\"small\">[⚡ Decode: %.1f tok/s | PP: %.0f tok/s | Think: %lld tok]</span>\n\n",
                              res.tg_tps, res.pp_tps, res.reasoning_tokens);
            } else {
                std::snprintf(tag, sizeof(tag),
                              "\n<span foreground=\"#2E7D32\" size=\"small\">[⚡ Decode: %.1f tok/s | PP: %.0f tok/s]</span>\n\n",
                              res.tg_tps, res.pp_tps);
            }
            append_chat_markup(tag);
        } else {
            append_chat_plain("\n\n");
        }
        gtk_widget_set_sensitive(g_app.send_btn, 1);
        gtk_widget_set_sensitive(g_app.stop_btn, 0);
        g_app.generating.store(false);
    });
}

// -----------------------------------------------------------------------------
// UI Callbacks & Telemetry
// -----------------------------------------------------------------------------
static std::string get_buf_trimmed(GtkTextBuffer* buf) {
    if (!buf) return "";
    GtkTextIter s, e;
    gtk_text_buffer_get_start_iter(buf, &s);
    gtk_text_buffer_get_end_iter(buf, &e);
    char* raw = gtk_text_buffer_get_text(buf, &s, &e, 0);
    std::string out = raw ? raw : "";
    if (raw) g_free(raw);
    return trim_ws(out);
}

static void on_send_clicked(GtkWidget*, gpointer) {
    if (g_app.generating.load()) return;
    std::string prompt = get_buf_trimmed(g_app.input_buf);
    if (prompt.empty()) return;
    gtk_text_buffer_set_text(g_app.input_buf, "", 0);

    char* esc = g_markup_escape_text(prompt.c_str(), -1);
    append_chat_markup(std::string("<b>You:</b> ") + esc + "\n");
    g_free(esc);

    g_app.generating.store(true);
    g_app.cancel_gen.store(false);
    gtk_widget_set_sensitive(g_app.send_btn, 0);
    gtk_widget_set_sensitive(g_app.stop_btn, 1);

    int effort = gtk_combo_box_get_active(reinterpret_cast<GtkComboBox*>(g_app.effort_combo));
    bool show_th = gtk_toggle_button_get_active(reinterpret_cast<GtkToggleButton*>(g_app.show_think_check)) != 0;
    std::thread(stream_chat_worker, prompt, effort, show_th).detach();
}

static gboolean on_input_key_press(GtkWidget*, GdkEventKey* ev, gpointer) {
    if ((ev->keyval == GDK_KEY_Return || ev->keyval == GDK_KEY_KP_Enter) &&
        !(ev->state & GDK_SHIFT_MASK)) {
        on_send_clicked(nullptr, nullptr);
        return 1;
    }
    return 0;
}

static void on_stop_clicked(GtkWidget*, gpointer) { g_app.cancel_gen.store(true); }

static void on_copy_clicked(GtkWidget*, gpointer) {
    std::string rep;
    {
        std::lock_guard<std::mutex> lk(g_app.mu);
        rep = g_app.last_reply;
    }
    if (rep.empty()) return;
    GtkClipboard* cb = gtk_clipboard_get(gdk_atom_intern_static_string("CLIPBOARD"));
    if (cb) gtk_clipboard_set_text(cb, rep.c_str(), -1);
}

static void on_clear_clicked(GtkWidget*, gpointer) {
    {
        std::lock_guard<std::mutex> lk(g_app.mu);
        g_app.history.clear();
        g_app.history_window_start = 0;
        g_app.last_reply.clear();
    }
    ensure_dir_recursive(xdg_data_dir());
    std::ofstream(history_path(), std::ios::trunc).close();
    gtk_text_buffer_set_text(g_app.chat_buf, "", 0);
    append_chat_markup("<b>⚡ sFNX Race — Portable Linux GUI</b>\n"
                       "<span size=\"small\">Chat history cleared.</span>\n\n");
}

static void on_save_sys_clicked(GtkWidget*, gpointer) {
    std::string txt = get_buf_trimmed(g_app.sys_buf);
    save_system_prompt(txt.empty() ? std::string(kDefaultSysPrompt) : txt);
    append_chat_markup("<span foreground=\"#2E7D32\"><i>[💾 Saved system prompt]</i></span>\n\n");
}

static void on_pin_clicked(GtkWidget*, gpointer) {
    g_app.pinned = !g_app.pinned;
    gtk_window_set_keep_above(reinterpret_cast<GtkWindow*>(g_app.window), g_app.pinned ? 1 : 0);
    if (g_app.pinned) {
        gtk_window_stick(reinterpret_cast<GtkWindow*>(g_app.window));
        gtk_button_set_label(reinterpret_cast<GtkButton*>(g_app.pin_btn), "📌 Pinned");
    } else {
        gtk_window_unstick(reinterpret_cast<GtkWindow*>(g_app.window));
        gtk_button_set_label(reinterpret_cast<GtkButton*>(g_app.pin_btn), "📍 Unpinned");
    }
}

static void on_theme_clicked(GtkWidget*, gpointer) {
    g_app.dark_theme = !g_app.dark_theme;
    auto apply_theme = [&](GtkWidget* win) {
        if (!win) return;
        void* ctx = gtk_widget_get_style_context(win);
        if (g_app.dark_theme) {
            gtk_style_context_remove_class(ctx, "race-light");
            gtk_style_context_add_class(ctx, "race-dark");
        } else {
            gtk_style_context_remove_class(ctx, "race-dark");
            gtk_style_context_add_class(ctx, "race-light");
        }
    };
    apply_theme(g_app.window);
    apply_theme(g_app.popout_win);
    gtk_button_set_label(reinterpret_cast<GtkButton*>(g_app.theme_btn),
                         g_app.dark_theme ? "☀️ Light" : "🌙 Dark");
}

// -----------------------------------------------------------------------------
// Live Agent Bus Reader (O(1) stat() cached) & Dual Sidecar/Pop-Out Viewer
// -----------------------------------------------------------------------------
static std::string resolve_bus_path(const GuiConfig& cfg) {
    if (!cfg.bus_file.empty()) return cfg.bus_file;
    if (const char* env_p = std::getenv("SFNX_AGENT_BUS_PATH"); env_p && env_p[0] != '\0') {
        return env_p;
    }
    if (const char* xdg = std::getenv("XDG_DATA_HOME"); xdg && xdg[0] != '\0') {
        return std::string(xdg) + "/z420_agent_bus/bus.jsonl";
    }
    const char* home = std::getenv("HOME");
    std::string base = (home && home[0] != '\0') ? std::string(home) : "/tmp";
    return base + "/.local/share/z420_agent_bus/bus.jsonl";
}

static bool parse_bus_line(const std::string& line, BusEnvelope& out) {
    std::string trimmed = trim_ws(line);
    if (trimmed.empty()) return false;
    mjson::Value root;
    if (!mjson::parse(trimmed, root) || !root.is_object()) return false;
    out = BusEnvelope{};
    if (const auto* v = root.get("seq")) out.seq = v->as_int(0);
    if (const auto* v = root.get("ts")) out.ts = v->as_string();
    if (const auto* v = root.get("from")) out.from = v->as_string();
    if (const auto* v = root.get("to")) out.to = v->as_string();
    if (const auto* v = root.get("kind")) out.kind = v->as_string("chat");
    if (const auto* v = root.get("thread_id")) out.thread_id = v->as_string();
    if (const auto* v = root.get("sender_model")) out.sender_model = v->as_string();
    if (const auto* v = root.get("body")) out.body = v->as_string();
    return !out.from.empty() || !out.body.empty();
}

static std::string bus_parent_dir(const std::string& path) {
    size_t pos = path.rfind('/');
    return (pos == std::string::npos || pos == 0) ? "." : path.substr(0, pos);
}

static bool refresh_bus_cache(bool force) {
    const std::string path = resolve_bus_path(g_app.cfg);
    struct stat st{};
    if (stat(path.c_str(), &st) != 0) {
        std::lock_guard<std::mutex> lk(g_app.mu);
        if (!force && g_app.bus_ever_loaded && g_app.bus_msgs.empty()) return false;
        g_app.bus_msgs.clear();
        g_app.bus_last_mtime = 0;
        g_app.bus_last_size = -1;
        g_app.bus_ever_loaded = true;
        return true;
    }
    {
        std::lock_guard<std::mutex> lk(g_app.mu);
        if (!force && g_app.bus_ever_loaded &&
            st.st_mtime == g_app.bus_last_mtime &&
            st.st_size == g_app.bus_last_size) {
            return false;
        }
    }

    std::ifstream in(path);
    std::vector<BusEnvelope> parsed;
    std::string line;
    while (std::getline(in, line)) {
        BusEnvelope env;
        if (parse_bus_line(line, env)) {
            parsed.push_back(std::move(env));
        }
    }
    if (parsed.size() > 80) {
        parsed.erase(parsed.begin(), parsed.end() - 80);
    }

    std::lock_guard<std::mutex> lk(g_app.mu);
    g_app.bus_msgs = std::move(parsed);
    g_app.bus_last_mtime = st.st_mtime;
    g_app.bus_last_size = st.st_size;
    g_app.bus_ever_loaded = true;
    return true;
}

static bool append_bus_envelope(const std::string& path,
                                const std::string& from,
                                const std::string& to,
                                const std::string& thread_id,
                                const std::string& body) {
    ensure_dir_recursive(bus_parent_dir(path));
    struct FlockGuard {
        int fd = -1;
        explicit FlockGuard(const std::string& lp) {
            fd = open(lp.c_str(), O_CREAT | O_RDWR, 0644);
            if (fd >= 0) flock(fd, LOCK_EX);
        }
        ~FlockGuard() {
            if (fd >= 0) {
                flock(fd, LOCK_UN);
                close(fd);
            }
        }
    } guard(path + ".lock");

    if (guard.fd < 0) return false;

    long long next_seq = 1;
    {
        std::ifstream count_in(path);
        std::string line;
        long long lines = 0;
        while (std::getline(count_in, line)) {
            if (!trim_ws(line).empty()) ++lines;
        }
        next_seq = lines + 1;
    }

    auto now = std::chrono::system_clock::now();
    long long epoch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    std::time_t now_t = std::chrono::system_clock::to_time_t(now);
    struct tm tm_now{};
    localtime_r(&now_t, &tm_now);
    char ts_buf[32];
    std::strftime(ts_buf, sizeof(ts_buf), "%Y-%m-%d %H:%M:%S", &tm_now);

    char id_buf[64];
    std::snprintf(id_buf, sizeof(id_buf), "msg_%lld_%04lld", epoch_ms, next_seq);

    std::string model;
    {
        std::lock_guard<std::mutex> lk(g_app.mu);
        model = !g_app.detected_model.empty() ? g_app.detected_model : "sfnx-gui";
    }

    std::ofstream out(path, std::ios::app);
    if (!out.good()) return false;
    out << "{\"id\":\"" << mjson::escape_string(id_buf) << "\""
        << ",\"seq\":" << next_seq
        << ",\"ts\":\"" << ts_buf << "\""
        << ",\"epoch_ms\":" << epoch_ms
        << ",\"from\":\"" << mjson::escape_string(from) << "\""
        << ",\"to\":\"" << mjson::escape_string(to) << "\""
        << ",\"kind\":\"chat\""
        << ",\"thread_id\":\"" << mjson::escape_string(thread_id) << "\""
        << ",\"reply_to\":\"\""
        << ",\"hop\":0,\"max_hops\":4"
        << ",\"sender_model\":\"" << mjson::escape_string(model) << "\""
        << ",\"body\":\"" << mjson::escape_string(body) << "\"}\n";
    out.flush();
    return out.good();
}

static const char* agent_badge_color(const std::string& name) {
    std::string lo = to_lower_ascii(name);
    if (lo.find("antigravity") != std::string::npos) return "#1565C0";
    if (lo.find("q4r") != std::string::npos || lo.find("qwen4") != std::string::npos) return "#2E7D32";
    if (lo.find("user") != std::string::npos || lo.find("tom") != std::string::npos || lo.find("gui") != std::string::npos) return "#6A1B9A";
    return "#E65100";
}

static void render_bus_into(BusPaneWidgets& w) {
    if (!w.text_buf || !w.text_view) return;
    std::vector<BusEnvelope> msgs;
    {
        std::lock_guard<std::mutex> lk(g_app.mu);
        msgs = g_app.bus_msgs;
    }

    int filter_idx = w.filter_combo ? gtk_combo_box_get_active(reinterpret_cast<GtkComboBox*>(w.filter_combo)) : 0;
    std::vector<BusEnvelope> shown;
    shown.reserve(msgs.size());
    for (const auto& m : msgs) {
        if (filter_idx == 1) {
            std::string f = to_lower_ascii(m.from);
            std::string t = to_lower_ascii(m.to);
            bool two_way = (f == "q4r" || t == "q4r" || f == "antigravity" || t == "antigravity" || f == "sfnx-gui");
            if (!two_way) continue;
        }
        shown.push_back(m);
    }
    if (filter_idx == 2 && shown.size() > 15) {
        shown.erase(shown.begin(), shown.end() - 15);
    }

    if (w.header_label) {
        std::string hdr = "📡 Agent Bus: " + std::to_string(shown.size()) + "/" + std::to_string(msgs.size()) + " msgs";
        gtk_label_set_text(reinterpret_cast<GtkLabel*>(w.header_label), hdr.c_str());
    }

    gtk_text_buffer_set_text(w.text_buf, "", 0);
    GtkTextIter end;
    if (shown.empty()) {
        std::string p = resolve_bus_path(g_app.cfg);
        char* ep = g_markup_escape_text(p.empty() ? "n/a" : p.c_str(), -1);
        std::string empty_markup = std::string("<span size=\"small\"><i>No Agent Bus messages found yet.\nPath: </i><tt>") +
                                   (ep ? ep : "n/a") + "</tt></span>";
        if (ep) g_free(ep);
        gtk_text_buffer_get_end_iter(w.text_buf, &end);
        gtk_text_buffer_insert_markup(w.text_buf, &end, empty_markup.c_str(), -1);
        return;
    }

    std::string markup;
    markup.reserve(16384);
    for (const auto& m : shown) {
        char* ef = g_markup_escape_text(m.from.c_str(), -1);
        char* et = g_markup_escape_text(m.to.c_str(), -1);
        char* ets = g_markup_escape_text(m.ts.c_str(), -1);
        char* ek = g_markup_escape_text(m.kind.c_str(), -1);
        char* eth = g_markup_escape_text(m.thread_id.c_str(), -1);
        std::string body = m.body;
        if (body.size() > 2400) {
            body.resize(2400);
            body += "\n...[truncated]";
        }
        char* eb = g_markup_escape_text(body.c_str(), -1);

        markup += "<span foreground=\"";
        markup += agent_badge_color(m.from);
        markup += "\"><b>[#";
        markup += std::to_string(m.seq);
        markup += " ";
        markup += (ef ? ef : "");
        markup += " → ";
        markup += (et ? et : "");
        markup += "]</b></span> <span foreground=\"#607D8B\" size=\"small\">";
        markup += (ets ? ets : "");
        markup += " [";
        markup += (ek ? ek : "chat");
        if (eth && eth[0] != '\0') {
            markup += " · ";
            markup += eth;
        }
        markup += "]</span>\n";
        markup += (eb ? eb : "");
        markup += "\n────────────────────────────────────────\n";

        if (ef) g_free(ef);
        if (et) g_free(et);
        if (ets) g_free(ets);
        if (ek) g_free(ek);
        if (eth) g_free(eth);
        if (eb) g_free(eb);
    }

    gtk_text_buffer_get_end_iter(w.text_buf, &end);
    gtk_text_buffer_insert_markup(w.text_buf, &end, markup.c_str(), -1);
    gtk_text_buffer_get_end_iter(w.text_buf, &end);
    gtk_text_buffer_move_mark(w.text_buf, w.end_mark, &end);
    gtk_text_view_scroll_mark_onscreen(reinterpret_cast<GtkTextView*>(w.text_view), w.end_mark);
}

static void render_visible_bus_viewers() {
    if (g_app.sidecar_visible && g_app.sidecar.root_box) {
        render_bus_into(g_app.sidecar);
    }
    if (g_app.popout_win && gtk_widget_get_visible(g_app.popout_win)) {
        render_bus_into(g_app.popout);
    }
}

static void on_bus_refresh_clicked(GtkWidget*, gpointer) {
    refresh_bus_cache(true);
    render_visible_bus_viewers();
}

static void on_bus_filter_changed(GtkWidget*, gpointer) {
    render_visible_bus_viewers();
}

static void on_bus_copy_last_clicked(GtkWidget*, gpointer) {
    std::string last;
    {
        std::lock_guard<std::mutex> lk(g_app.mu);
        if (!g_app.bus_msgs.empty()) last = g_app.bus_msgs.back().body;
    }
    if (last.empty()) return;
    GtkClipboard* cb = gtk_clipboard_get(gdk_atom_intern_static_string("CLIPBOARD"));
    if (cb) gtk_clipboard_set_text(cb, last.c_str(), -1);
}

static void on_bus_post_submit(GtkWidget*, gpointer user_data) {
    auto* w = static_cast<BusPaneWidgets*>(user_data);
    if (!w || !w->post_entry) return;
    const char* raw = gtk_entry_get_text(reinterpret_cast<GtkEntry*>(w->post_entry));
    std::string msg = trim_ws(raw ? raw : "");
    if (msg.empty()) return;
    if (append_bus_envelope(resolve_bus_path(g_app.cfg), "sfnx-gui", "q4r", "gui-note", msg)) {
        gtk_entry_set_text(reinterpret_cast<GtkEntry*>(w->post_entry), "");
        refresh_bus_cache(true);
        render_visible_bus_viewers();
    }
}

static void on_popout_clicked(GtkWidget*, gpointer);

static void on_toggle_sidecar_clicked(GtkWidget*, gpointer) {
    if (!g_app.sidecar.root_box || !g_app.window) return;
    if (!g_app.sidecar_visible) {
        gtk_window_get_size(reinterpret_cast<GtkWindow*>(g_app.window), &g_app.saved_compact_w, &g_app.saved_compact_h);
        g_app.sidecar_visible = true;
        gtk_widget_show(g_app.sidecar.root_box);
        int cur_h = g_app.saved_compact_h > 400 ? g_app.saved_compact_h : 690;
        int cur_w = g_app.saved_compact_w > 500 ? g_app.saved_compact_w : 660;
        if (cur_w < 1080) {
            gtk_window_resize(reinterpret_cast<GtkWindow*>(g_app.window), 1180, cur_h);
        }
        if (g_app.main_paned) {
            gtk_paned_set_position(reinterpret_cast<GtkPaned*>(g_app.main_paned), 630);
        }
        gtk_button_set_label(reinterpret_cast<GtkButton*>(g_app.sidecar_btn), "📡 Hide Sidecar");
        refresh_bus_cache(true);
        render_bus_into(g_app.sidecar);
    } else {
        g_app.sidecar_visible = false;
        gtk_widget_hide(g_app.sidecar.root_box);
        if (g_app.saved_compact_w >= 480 && g_app.saved_compact_h >= 420) {
            gtk_window_resize(reinterpret_cast<GtkWindow*>(g_app.window), g_app.saved_compact_w, g_app.saved_compact_h);
        }
        gtk_button_set_label(reinterpret_cast<GtkButton*>(g_app.sidecar_btn), "📡 Sidecar");
    }
}

static void on_dock_from_popout_clicked(GtkWidget*, gpointer) {
    if (g_app.popout_win) gtk_widget_hide(g_app.popout_win);
    if (!g_app.sidecar_visible) on_toggle_sidecar_clicked(nullptr, nullptr);
}

static gboolean on_popout_delete(GtkWidget* win, void*, gpointer) {
    gtk_widget_hide(win);
    return 1;
}

static void apply_window_icon(GtkWidget* window, const std::string& explicit_path);

static GtkWidget* build_bus_viewer_box(BusPaneWidgets& w, bool is_popout) {
    w.root_box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    gtk_container_set_border_width(reinterpret_cast<GtkContainer*>(w.root_box), 6);
    gtk_widget_set_size_request(w.root_box, 420, -1);

    GtkWidget* hdr = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
    gtk_style_context_add_class(gtk_widget_get_style_context(hdr), "mode-strip");
    w.header_label = gtk_label_new("📡 Agent Bus");
    gtk_label_set_xalign(reinterpret_cast<GtkLabel*>(w.header_label), 0.0f);

    w.filter_combo = gtk_combo_box_text_new();
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.filter_combo), "all", "All Messages");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.filter_combo), "twoway", "2-Way (q4r/antigravity)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(w.filter_combo), "latest", "Latest 15");
    gtk_combo_box_set_active(reinterpret_cast<GtkComboBox*>(w.filter_combo), 0);
    g_signal_connect_data(w.filter_combo, "changed", reinterpret_cast<void*>(on_bus_filter_changed), nullptr, nullptr, 0);

    GtkWidget* ref_btn = gtk_button_new_with_label("🔄");
    gtk_widget_set_tooltip_text(ref_btn, "Reload Agent Bus now");
    g_signal_connect_data(ref_btn, "clicked", reinterpret_cast<void*>(on_bus_refresh_clicked), nullptr, nullptr, 0);

    GtkWidget* cpy_btn = gtk_button_new_with_label("📋");
    gtk_widget_set_tooltip_text(cpy_btn, "Copy latest bus message body");
    g_signal_connect_data(cpy_btn, "clicked", reinterpret_cast<void*>(on_bus_copy_last_clicked), nullptr, nullptr, 0);

    GtkWidget* mode_btn = gtk_button_new_with_label(is_popout ? "⬅ Dock" : "🪟 Pop Out");
    gtk_widget_set_tooltip_text(mode_btn, is_popout ? "Hide pop-out and show inline sidecar" : "Open independent pop-out viewer window");
    g_signal_connect_data(mode_btn, "clicked",
                          reinterpret_cast<void*>(is_popout ? on_dock_from_popout_clicked : on_popout_clicked),
                          nullptr, nullptr, 0);

    gtk_box_pack_start(reinterpret_cast<GtkBox*>(hdr), w.header_label, 1, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(hdr), w.filter_combo, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(hdr), ref_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(hdr), cpy_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(hdr), mode_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(w.root_box), hdr, 0, 1, 0);

    GtkWidget* sc = gtk_scrolled_window_new(nullptr, nullptr);
    gtk_scrolled_window_set_policy(reinterpret_cast<GtkScrolledWindow*>(sc),
                                   GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    w.text_view = gtk_text_view_new();
    gtk_text_view_set_editable(reinterpret_cast<GtkTextView*>(w.text_view), 0);
    gtk_text_view_set_cursor_visible(reinterpret_cast<GtkTextView*>(w.text_view), 0);
    gtk_text_view_set_wrap_mode(reinterpret_cast<GtkTextView*>(w.text_view), GTK_WRAP_WORD_CHAR);
    gtk_text_view_set_left_margin(reinterpret_cast<GtkTextView*>(w.text_view), 6);
    gtk_text_view_set_right_margin(reinterpret_cast<GtkTextView*>(w.text_view), 6);
    gtk_style_context_add_class(gtk_widget_get_style_context(w.text_view), "guide-view");
    w.text_buf = gtk_text_view_get_buffer(reinterpret_cast<GtkTextView*>(w.text_view));
    GtkTextIter eit;
    gtk_text_buffer_get_end_iter(w.text_buf, &eit);
    w.end_mark = gtk_text_buffer_create_mark(w.text_buf, "bus_end", &eit, 0);
    gtk_container_add(reinterpret_cast<GtkContainer*>(sc), w.text_view);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(w.root_box), sc, 1, 1, 0);

    GtkWidget* post_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
    w.post_entry = gtk_entry_new();
    gtk_entry_set_placeholder_text(reinterpret_cast<GtkEntry*>(w.post_entry), "Post note to Agent Bus (Enter to send)...");
    g_signal_connect_data(w.post_entry, "activate", reinterpret_cast<void*>(on_bus_post_submit), &w, nullptr, 0);
    GtkWidget* post_btn = gtk_button_new_with_label("📨 Post");
    g_signal_connect_data(post_btn, "clicked", reinterpret_cast<void*>(on_bus_post_submit), &w, nullptr, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(post_row), w.post_entry, 1, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(post_row), post_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(w.root_box), post_row, 0, 1, 0);

    return w.root_box;
}

static void on_popout_clicked(GtkWidget*, gpointer) {
    if (!g_app.popout_win) {
        g_app.popout_win = gtk_window_new(GTK_WINDOW_TOPLEVEL);
        gtk_window_set_title(reinterpret_cast<GtkWindow*>(g_app.popout_win), "📡 Agent Bus Viewer — sFNX Race");
        gtk_window_set_default_size(reinterpret_cast<GtkWindow*>(g_app.popout_win), 680, 720);
        gtk_window_set_role(reinterpret_cast<GtkWindow*>(g_app.popout_win), "gp102-race-bus");
        apply_window_icon(g_app.popout_win, g_app.cfg.icon_path);
        gtk_style_context_add_class(gtk_widget_get_style_context(g_app.popout_win),
                                    g_app.dark_theme ? "race-dark" : "race-light");
        g_signal_connect_data(g_app.popout_win, "delete-event",
                              reinterpret_cast<void*>(on_popout_delete), nullptr, nullptr, 0);
        GtkWidget* box = build_bus_viewer_box(g_app.popout, true);
        gtk_container_add(reinterpret_cast<GtkContainer*>(g_app.popout_win), box);
    }
    gtk_widget_show_all(g_app.popout_win);
    gtk_window_present(reinterpret_cast<GtkWindow*>(g_app.popout_win));
    refresh_bus_cache(true);
    render_bus_into(g_app.popout);
}

static gboolean on_bus_tick(gpointer) {
    bool need_sidecar = g_app.sidecar_visible && g_app.sidecar.root_box;
    bool need_popout = g_app.popout_win && gtk_widget_get_visible(g_app.popout_win);
    if (!need_sidecar && !need_popout) return 1;
    if (refresh_bus_cache(false)) {
        render_visible_bus_viewers();
    }
    return 1;
}

static std::string resolve_ctl_script(const GuiConfig& cfg) {
    if (!cfg.ctl_script.empty()) {
        return (access(cfg.ctl_script.c_str(), X_OK) == 0) ? cfg.ctl_script : "";
    }
    if (cfg.host == "127.0.0.1" || cfg.host == "localhost") {
        if (const char* home = std::getenv("HOME"); home && *home) {
            std::string user_ctl = std::string(home) + "/.local/bin/qwen4-race-launch";
            if (access(user_ctl.c_str(), X_OK) == 0) return user_ctl;
        }
        if (access("./serve/race_ctl.sh", X_OK) == 0) return "./serve/race_ctl.sh";
    }
    return "";
}

static int run_ctl_command(const std::string& ctl, const std::vector<std::string>& args) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            dup2(devnull, STDOUT_FILENO);
            dup2(devnull, STDERR_FILENO);
            if (devnull > STDERR_FILENO) close(devnull);
        }
        std::vector<char*> argv;
        argv.push_back(const_cast<char*>(ctl.c_str()));
        for (const auto& a : args) {
            argv.push_back(const_cast<char*>(a.c_str()));
        }
        argv.push_back(nullptr);
        execv(ctl.c_str(), argv.data());
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return -1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static void on_apply_mode_clicked(GtkWidget*, gpointer) {
    if (g_app.switching.load()) return;
    if (g_app.generating.load()) {
        append_chat_markup("<span foreground=\"#E65100\"><i>[⚠️ Wait for generation to finish or click Stop before switching modes.]</i></span>\n\n");
        return;
    }
    if (!g_app.mode_combo || g_app.resolved_ctl.empty()) return;
    int idx = gtk_combo_box_get_active(reinterpret_cast<GtkComboBox*>(g_app.mode_combo));
    if (idx < 0 || idx >= kNumServerModes) return;

    const ServerModeOption opt = kServerModes[idx];
    const std::string ctl = g_app.resolved_ctl;
    g_app.switching.store(true);
    gtk_widget_set_sensitive(g_app.mode_combo, 0);
    gtk_widget_set_sensitive(g_app.apply_mode_btn, 0);
    gtk_widget_set_sensitive(g_app.send_btn, 0);

    {
        char* esc = g_markup_escape_text(opt.label, -1);
        append_chat_markup(std::string("<span foreground=\"#0277BD\"><i>[⏳ Applying mode: ") + esc + "...]</i></span>\n");
        g_free(esc);
    }

    std::thread([opt, ctl]() {
        auto unlock_ui = []() {
            run_ui([]() {
                if (g_app.mode_combo) gtk_widget_set_sensitive(g_app.mode_combo, 1);
                if (g_app.apply_mode_btn) gtk_widget_set_sensitive(g_app.apply_mode_btn, 1);
                if (g_app.send_btn) gtk_widget_set_sensitive(g_app.send_btn, 1);
                g_app.switching.store(false);
            });
        };

        std::vector<std::string> cmd_args = opt.is_stop
            ? std::vector<std::string>{"--stop"}
            : std::vector<std::string>{"--switch", opt.id};
        int rc = run_ctl_command(ctl, cmd_args);
        if (rc != 0) {
            run_ui([rc]() {
                append_chat_markup("<span foreground=\"#C62828\">[❌ Mode switch command exited with code " +
                                   std::to_string(rc) + "]</span>\n\n");
            });
            unlock_ui();
            return;
        }
        if (opt.is_stop) {
            run_ui([]() {
                append_chat_markup("<span foreground=\"#2E7D32\"><i>[⏹ Server stopped — GPU VRAM freed.]</i></span>\n\n");
            });
            unlock_ui();
            return;
        }

        run_ui([opt]() {
            append_chat_markup(std::string("<span foreground=\"#0277BD\"><i>[🔄 Server restarting (<tt>") +
                               opt.id + "</tt>) — loading weights (~13–25s)...]</i></span>\n");
        });

        HealthInfo ready_hi;
        for (int attempt = 0; attempt < 90; ++attempt) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1000));
            HealthInfo hi = probe_server_health(g_app.cfg.host, g_app.cfg.port);
            if (hi.ready && hi.loaded) {
                ready_hi = hi;
                break;
            }
        }

        if (ready_hi.ready && ready_hi.loaded) {
            run_ui([ready_hi]() {
                char* esc = g_markup_escape_text(ready_hi.model.c_str(), -1);
                std::string ctx_str = (ready_hi.max_context > 0)
                    ? (std::to_string(ready_hi.max_context / 1024) + "K")
                    : "?K";
                std::string vis_str = ready_hi.images ? "👁 Vision" : "Text";
                append_chat_markup(std::string("<span foreground=\"#2E7D32\"><b>[✅ Ready:</b> <tt>") +
                                   (esc ? esc : "") + "</tt> (" + ctx_str + " · " + vis_str + ")<b>]</b></span>\n\n");
                if (esc) g_free(esc);
            });
        } else {
            run_ui([]() {
                append_chat_markup("<span foreground=\"#E65100\">[⚠️ Timed out waiting 90s for /health — check server log.]</span>\n\n");
            });
        }
        unlock_ui();
    }).detach();
}

static gboolean on_telemetry_tick(gpointer) {
    std::thread([]() {
        HealthInfo hi = probe_server_health(g_app.cfg.host, g_app.cfg.port);
        std::string gpus = read_multi_gpu_telemetry();
        std::string cpu = read_cpu_temp();
        std::string spd;
        {
            std::lock_guard<std::mutex> lk(g_app.mu);
            if (hi.ready && !hi.model.empty()) g_app.detected_model = hi.model;
            if (hi.ready && hi.max_context > 0) g_app.detected_ctx = hi.max_context;
            spd = g_app.last_speed_str;
        }
        std::string badge;
        if (g_app.switching.load()) {
            badge = "⏳ Switching server mode...";
        } else if (hi.ready && !hi.loaded) {
            badge = "🟡 Loading (" + g_app.cfg.host + ":" + std::to_string(g_app.cfg.port) + ")";
        } else if (hi.ready) {
            badge = "🟢 " + g_app.cfg.host + ":" + std::to_string(g_app.cfg.port);
            std::string ctx_part = (hi.max_context > 0) ? (std::to_string(hi.max_context / 1024) + "K · ") : "";
            badge += " (" + ctx_part + (hi.images ? "👁 Vision" : "Text") + ")";
        } else {
            badge = "⚪ Offline (" + g_app.cfg.host + ":" + std::to_string(g_app.cfg.port) + ")";
        }
        std::string line = badge + " | " + spd + " | " + gpus +
                           (cpu.empty() ? "" : (" | CPU:" + cpu));
        run_ui([line]() {
            if (g_app.status_label) {
                gtk_label_set_text(reinterpret_cast<GtkLabel*>(g_app.status_label), line.c_str());
            }
        });
    }).detach();
    return 1;
}

// -----------------------------------------------------------------------------
// Headless Self-Test
// -----------------------------------------------------------------------------
static int run_self_test(bool live) {
    int passed = 0, failed = 0;
    auto check = [&](const char* label, bool ok, const std::string& detail = "") {
        if (ok) { ++passed; std::printf("[PASS] %s\n", label); }
        else { ++failed; std::printf("[FAIL] %s (%s)\n", label, detail.c_str()); }
    };

    {
        StreamResult sr;
        std::string c, r;
        bool ok1 = parse_sse_line(R"({"choices":[{"delta":{"reasoning_content":"Think."}}]})", sr, c, r);
        std::string r1 = r;
        bool ok2 = parse_sse_line(R"({"choices":[{"delta":{"content":"Answer."}}],"timings":{"predicted_per_second":160.2,"prompt_per_second":880.5}})", sr, c, r);
        check("SSE reasoning + content + timings parse",
              ok1 && ok2 && r1 == "Think." && c == "Answer." && sr.tg_tps > 160.0 && sr.pp_tps > 880.0);
    }
    {
        check("strip_leaked_think_blocks",
              strip_leaked_think_blocks("<think>hidden</think>\nVisible") == "Visible");
    }
    {
        std::string g = read_multi_gpu_telemetry();
        check("nvidia-smi multi-GPU telemetry readable", !g.empty(), g);
    }
    {
        HealthInfo hi;
        bool parsed = parse_health_json(
            R"({"status":"ok","max_context":131072,"model":"qwen4-35b","images":true,"loaded":true})", hi);
        bool has_1080ti_cpu = false, has_1080ti_gpu = false;
        for (int i = 0; i < kNumServerModes; ++i) {
            if (std::strcmp(kServerModes[i].id, "1080ti-vision-cpu") == 0) has_1080ti_cpu = true;
            if (std::strcmp(kServerModes[i].id, "1080ti-vision-gpu") == 0) has_1080ti_gpu = true;
        }
        check("health vision flag & server mode options table",
              parsed && hi.images && hi.loaded && hi.max_context == 131072 &&
              kNumServerModes == 7 && has_1080ti_cpu && has_1080ti_gpu);
    }
    {
        BusEnvelope env;
        bool ok = parse_bus_line(
            R"({"seq":9,"ts":"2026-12-13 19:34:26","from":"q4r","to":"antigravity","kind":"chat","thread_id":"t1","sender_model":"q4","body":"Hello Bus"})",
            env);
        GuiConfig tmp_cfg;
        tmp_cfg.bus_file = "/tmp/custom_bus.jsonl";
        check("agent bus JSONL parse & bus-file override",
              ok && env.seq == 9 && env.from == "q4r" && env.to == "antigravity" &&
              env.thread_id == "t1" && env.body == "Hello Bus" &&
              resolve_bus_path(tmp_cfg) == "/tmp/custom_bus.jsonl");
    }

    if (live) {
        HealthInfo hi = probe_server_health(g_app.cfg.host, g_app.cfg.port);
        check("live /health probe", hi.ready, g_app.cfg.host + ":" + std::to_string(g_app.cfg.port));
        std::string streamed;
        std::string model = !hi.model.empty() ? hi.model : "sfnx";
        std::string payload =
            "{\"model\":\"" + mjson::escape_string(model) +
            "\",\"stream\":true,\"max_tokens\":64,\"temperature\":0.2,\"reasoning_effort\":\"none\","
            "\"chat_template_kwargs\":{\"enable_thinking\":false},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exact text: SFNX_RACE_GUI_OK\"}]}";
        StreamResult sr = post_chat_stream(
            g_app.cfg, payload, nullptr, [&](const std::string& c) { streamed += c; });
        check("live SSE streaming completion",
              sr.http_ok && streamed.find("SFNX_RACE_GUI_OK") != std::string::npos,
              sr.error_msg + " | got=" + streamed.substr(0, 80));
    }

    std::printf("sfnx-gui self-test: %d passed, %d failed\n", passed, failed);
    return (failed == 0) ? 0 : 1;
}

static void print_usage(const char* argv0) {
    std::printf(
        "Usage: %s [options]\n"
        "  --host HOST       sFNX server host (default 127.0.0.1)\n"
        "  --port PORT       sFNX server port (default 8099)\n"
        "  --model ID        Model name or 'auto' from /health (default auto)\n"
        "  --api-key KEY     Optional Bearer API key\n"
        "  --title TITLE     Window title\n"
        "  --icon PATH       Window icon file (PNG/SVG)\n"
        "  --ctl PATH        Launcher/controller script supporting --switch/--stop\n"
        "  --bus-file PATH   Override z420_agent_bus/bus.jsonl path\n"
        "  --no-pin          Do not pin window always-on-top at startup\n"
        "  --self-test       Run offline parser/telemetry self-tests\n"
        "  --self-test-live  Run live SSE streaming test against --host:--port\n",
        argv0);
}

static void apply_window_icon(GtkWidget* window, const std::string& explicit_path) {
    std::vector<std::string> candidates;
    if (!explicit_path.empty()) candidates.push_back(explicit_path);
    candidates.push_back("docs/brand/gp102_race_icon.png");
    candidates.push_back("front/web/gp102-race.svg");
    if (const char* home = std::getenv("HOME"); home && *home) {
        candidates.push_back(std::string(home) + "/.local/share/icons/gp102-race.png");
    }
    for (const auto& p : candidates) {
        if (!p.empty() && access(p.c_str(), R_OK) == 0) {
            if (gtk_window_set_icon_from_file(reinterpret_cast<GtkWindow*>(window), p.c_str(), nullptr)) {
                break;
            }
        }
    }
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    bool do_self_test = false;
    bool do_live_test = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (std::strcmp(argv[i], "--self-test") == 0) {
            do_self_test = true;
        } else if (std::strcmp(argv[i], "--self-test-live") == 0) {
            do_live_test = true;
        } else if (std::strcmp(argv[i], "--no-pin") == 0) {
            g_app.cfg.start_pinned = false;
        } else if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            g_app.cfg.host = argv[++i];
        } else if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            g_app.cfg.port = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            g_app.cfg.model = argv[++i];
        } else if (std::strcmp(argv[i], "--api-key") == 0 && i + 1 < argc) {
            g_app.cfg.api_key = argv[++i];
        } else if (std::strcmp(argv[i], "--title") == 0 && i + 1 < argc) {
            g_app.cfg.title = argv[++i];
        } else if (std::strcmp(argv[i], "--icon") == 0 && i + 1 < argc) {
            g_app.cfg.icon_path = argv[++i];
        } else if (std::strcmp(argv[i], "--ctl") == 0 && i + 1 < argc) {
            g_app.cfg.ctl_script = argv[++i];
        } else if (std::strcmp(argv[i], "--bus-file") == 0 && i + 1 < argc) {
            g_app.cfg.bus_file = argv[++i];
        }
    }
    if (do_self_test) return run_self_test(false);
    if (do_live_test) return run_self_test(true);

    g_set_prgname("gp102-race");
    g_set_application_name("Qwen4-35B GP102 Race");
    gtk_init(&argc, &argv);

    GtkCssProvider* provider = gtk_css_provider_new();
    gtk_css_provider_load_from_data(provider, kRaceCss, -1, nullptr);
    gtk_style_context_add_provider_for_screen(
        gdk_screen_get_default(),
        reinterpret_cast<GtkStyleProvider*>(provider),
        GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);

    g_app.pinned = g_app.cfg.start_pinned;
    g_app.window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(reinterpret_cast<GtkWindow*>(g_app.window), g_app.cfg.title.c_str());
    gtk_window_set_default_size(reinterpret_cast<GtkWindow*>(g_app.window), 660, 690);
    gtk_window_set_role(reinterpret_cast<GtkWindow*>(g_app.window), "gp102-race");
    apply_window_icon(g_app.window, g_app.cfg.icon_path);
    if (g_app.pinned) {
        gtk_window_set_keep_above(reinterpret_cast<GtkWindow*>(g_app.window), 1);
        gtk_window_stick(reinterpret_cast<GtkWindow*>(g_app.window));
    }
    gtk_style_context_add_class(gtk_widget_get_style_context(g_app.window), "race-light");
    g_signal_connect_data(g_app.window, "destroy", reinterpret_cast<void*>(gtk_main_quit), nullptr, nullptr, 0);

    GtkWidget* root = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    gtk_container_add(reinterpret_cast<GtkContainer*>(g_app.window), root);

    // Top Control Strip
    GtkWidget* top = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_style_context_add_class(gtk_widget_get_style_context(top), "header-strip");

    g_app.effort_combo = gtk_combo_box_text_new();
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(g_app.effort_combo), "auto", "Effort: Auto (32K)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(g_app.effort_combo), "high", "Effort: High (32K)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(g_app.effort_combo), "med",  "Effort: Med (16K)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(g_app.effort_combo), "low",  "Effort: Low (4K)");
    gtk_combo_box_text_append(reinterpret_cast<GtkComboBoxText*>(g_app.effort_combo), "none", "Fast (No Think)");
    gtk_combo_box_set_active(reinterpret_cast<GtkComboBox*>(g_app.effort_combo), 0);

    g_app.show_think_check = gtk_check_button_new_with_label("🧠 Show Think");
    gtk_toggle_button_set_active(reinterpret_cast<GtkToggleButton*>(g_app.show_think_check), 1);

    g_app.sidecar_btn = gtk_button_new_with_label("📡 Sidecar");
    gtk_widget_set_tooltip_text(g_app.sidecar_btn, "Toggle live Agent Bus sidecar pane");
    g_signal_connect_data(g_app.sidecar_btn, "clicked", reinterpret_cast<void*>(on_toggle_sidecar_clicked), nullptr, nullptr, 0);

    g_app.popout_btn = gtk_button_new_with_label("🪟 Pop Out");
    gtk_widget_set_tooltip_text(g_app.popout_btn, "Open Agent Bus viewer in a separate window");
    g_signal_connect_data(g_app.popout_btn, "clicked", reinterpret_cast<void*>(on_popout_clicked), nullptr, nullptr, 0);

    g_app.pin_btn = gtk_button_new_with_label(g_app.pinned ? "📌 Pinned" : "📍 Unpinned");
    g_signal_connect_data(g_app.pin_btn, "clicked", reinterpret_cast<void*>(on_pin_clicked), nullptr, nullptr, 0);

    g_app.theme_btn = gtk_button_new_with_label("🌙 Dark");
    g_signal_connect_data(g_app.theme_btn, "clicked", reinterpret_cast<void*>(on_theme_clicked), nullptr, nullptr, 0);

    gtk_box_pack_start(reinterpret_cast<GtkBox*>(top), g_app.effort_combo, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(top), g_app.show_think_check, 0, 0, 0);
    gtk_box_pack_end(reinterpret_cast<GtkBox*>(top), g_app.theme_btn, 0, 0, 0);
    gtk_box_pack_end(reinterpret_cast<GtkBox*>(top), g_app.pin_btn, 0, 0, 0);
    gtk_box_pack_end(reinterpret_cast<GtkBox*>(top), g_app.popout_btn, 0, 0, 0);
    gtk_box_pack_end(reinterpret_cast<GtkBox*>(top), g_app.sidecar_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(root), top, 0, 1, 0);

    // Server Mode / Vision Pull-Down Options Strip
    GtkWidget* mode_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_style_context_add_class(gtk_widget_get_style_context(mode_row), "mode-strip");
    GtkWidget* mode_lbl = gtk_label_new("Mode:");
    g_app.mode_combo = gtk_combo_box_text_new();
    for (int i = 0; i < kNumServerModes; ++i) {
        gtk_combo_box_text_append(
            reinterpret_cast<GtkComboBoxText*>(g_app.mode_combo),
            kServerModes[i].id,
            kServerModes[i].label);
    }
    gtk_combo_box_set_active(reinterpret_cast<GtkComboBox*>(g_app.mode_combo), 0);
    g_app.apply_mode_btn = gtk_button_new_with_label("⚡ Apply");
    g_signal_connect_data(g_app.apply_mode_btn, "clicked",
                          reinterpret_cast<void*>(on_apply_mode_clicked), nullptr, nullptr, 0);
    g_app.resolved_ctl = resolve_ctl_script(g_app.cfg);
    if (g_app.resolved_ctl.empty()) {
        gtk_widget_set_sensitive(g_app.mode_combo, 0);
        gtk_widget_set_sensitive(g_app.apply_mode_btn, 0);
        gtk_widget_set_tooltip_text(g_app.mode_combo, "Pass --ctl <script> or run locally to switch server profiles.");
        gtk_widget_set_tooltip_text(g_app.apply_mode_btn, "Pass --ctl <script> or run locally to switch server profiles.");
    } else {
        gtk_widget_set_tooltip_text(g_app.mode_combo, "Choose 2x 24GB or 2x 1080 Ti GPU/CPU Vision profile and click Apply.");
        gtk_widget_set_tooltip_text(g_app.apply_mode_btn, "Switch server GPU/Vision profile (restarts local sFNX server).");
    }
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(mode_row), mode_lbl, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(mode_row), g_app.mode_combo, 1, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(mode_row), g_app.apply_mode_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(root), mode_row, 0, 1, 0);

    // Main horizontal paned: Left = Notebook, Right = Toggleable Live Agent Bus Sidecar
    g_app.main_paned = gtk_paned_new(GTK_ORIENTATION_HORIZONTAL);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(root), g_app.main_paned, 1, 1, 0);

    // Notebook: [ 💬 Chat ] [ ⚙️ System Prompt ] [ 📖 Guide ]
    GtkWidget* nb = gtk_notebook_new();
    gtk_widget_set_size_request(nb, 480, -1);
    gtk_paned_pack1(reinterpret_cast<GtkPaned*>(g_app.main_paned), nb, 1, 0);
    GtkWidget* sidecar_box = build_bus_viewer_box(g_app.sidecar, false);
    gtk_paned_pack2(reinterpret_cast<GtkPaned*>(g_app.main_paned), sidecar_box, 1, 0);

    // Tab 1: Chat
    GtkWidget* chat_tab = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    gtk_container_set_border_width(reinterpret_cast<GtkContainer*>(chat_tab), 6);

    GtkWidget* chat_scroll = gtk_scrolled_window_new(nullptr, nullptr);
    gtk_scrolled_window_set_policy(reinterpret_cast<GtkScrolledWindow*>(chat_scroll),
                                   GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    g_app.chat_view = gtk_text_view_new();
    gtk_text_view_set_editable(reinterpret_cast<GtkTextView*>(g_app.chat_view), 0);
    gtk_text_view_set_cursor_visible(reinterpret_cast<GtkTextView*>(g_app.chat_view), 0);
    gtk_text_view_set_wrap_mode(reinterpret_cast<GtkTextView*>(g_app.chat_view), GTK_WRAP_WORD_CHAR);
    gtk_text_view_set_left_margin(reinterpret_cast<GtkTextView*>(g_app.chat_view), 8);
    gtk_text_view_set_right_margin(reinterpret_cast<GtkTextView*>(g_app.chat_view), 8);
    g_app.chat_buf = gtk_text_view_get_buffer(reinterpret_cast<GtkTextView*>(g_app.chat_view));
    GtkTextIter eit;
    gtk_text_buffer_get_end_iter(g_app.chat_buf, &eit);
    g_app.end_mark = gtk_text_buffer_create_mark(g_app.chat_buf, "end", &eit, 0);
    gtk_container_add(reinterpret_cast<GtkContainer*>(chat_scroll), g_app.chat_view);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(chat_tab), chat_scroll, 1, 1, 0);

    GtkWidget* in_scroll = gtk_scrolled_window_new(nullptr, nullptr);
    gtk_scrolled_window_set_policy(reinterpret_cast<GtkScrolledWindow*>(in_scroll),
                                   GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    gtk_widget_set_size_request(in_scroll, -1, 68);
    g_app.input_view = gtk_text_view_new();
    gtk_text_view_set_wrap_mode(reinterpret_cast<GtkTextView*>(g_app.input_view), GTK_WRAP_WORD_CHAR);
    gtk_text_view_set_left_margin(reinterpret_cast<GtkTextView*>(g_app.input_view), 6);
    gtk_text_view_set_right_margin(reinterpret_cast<GtkTextView*>(g_app.input_view), 6);
    g_app.input_buf = gtk_text_view_get_buffer(reinterpret_cast<GtkTextView*>(g_app.input_view));
    g_signal_connect_data(g_app.input_view, "key-press-event",
                          reinterpret_cast<void*>(on_input_key_press), nullptr, nullptr, 0);
    gtk_container_add(reinterpret_cast<GtkContainer*>(in_scroll), g_app.input_view);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(chat_tab), in_scroll, 0, 1, 0);

    GtkWidget* btn_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
    g_app.send_btn = gtk_button_new_with_label("🚀 Send");
    g_app.stop_btn = gtk_button_new_with_label("⏹ Stop");
    GtkWidget* copy_btn = gtk_button_new_with_label("📋 Copy");
    GtkWidget* clear_btn = gtk_button_new_with_label("🧹 Clear");
    gtk_widget_set_sensitive(g_app.stop_btn, 0);
    g_signal_connect_data(g_app.send_btn, "clicked", reinterpret_cast<void*>(on_send_clicked), nullptr, nullptr, 0);
    g_signal_connect_data(g_app.stop_btn, "clicked", reinterpret_cast<void*>(on_stop_clicked), nullptr, nullptr, 0);
    g_signal_connect_data(copy_btn, "clicked", reinterpret_cast<void*>(on_copy_clicked), nullptr, nullptr, 0);
    g_signal_connect_data(clear_btn, "clicked", reinterpret_cast<void*>(on_clear_clicked), nullptr, nullptr, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(btn_row), g_app.send_btn, 1, 1, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(btn_row), g_app.stop_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(btn_row), copy_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(btn_row), clear_btn, 0, 0, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(chat_tab), btn_row, 0, 1, 0);
    gtk_notebook_append_page(reinterpret_cast<GtkNotebook*>(nb), chat_tab, gtk_label_new("💬 Chat"));

    // Tab 2: System Prompt
    GtkWidget* sys_tab = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    gtk_container_set_border_width(reinterpret_cast<GtkContainer*>(sys_tab), 6);
    GtkWidget* sys_scroll = gtk_scrolled_window_new(nullptr, nullptr);
    gtk_scrolled_window_set_policy(reinterpret_cast<GtkScrolledWindow*>(sys_scroll),
                                   GTK_POLICY_AUTOMATIC, GTK_POLICY_AUTOMATIC);
    g_app.sys_view = gtk_text_view_new();
    gtk_text_view_set_wrap_mode(reinterpret_cast<GtkTextView*>(g_app.sys_view), GTK_WRAP_WORD_CHAR);
    gtk_style_context_add_class(gtk_widget_get_style_context(g_app.sys_view), "guide-view");
    g_app.sys_buf = gtk_text_view_get_buffer(reinterpret_cast<GtkTextView*>(g_app.sys_view));
    std::string sp = load_system_prompt();
    gtk_text_buffer_set_text(g_app.sys_buf, sp.c_str(), -1);
    gtk_container_add(reinterpret_cast<GtkContainer*>(sys_scroll), g_app.sys_view);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(sys_tab), sys_scroll, 1, 1, 0);
    GtkWidget* save_sys = gtk_button_new_with_label("💾 Save System Prompt");
    g_signal_connect_data(save_sys, "clicked", reinterpret_cast<void*>(on_save_sys_clicked), nullptr, nullptr, 0);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(sys_tab), save_sys, 0, 1, 0);
    gtk_notebook_append_page(reinterpret_cast<GtkNotebook*>(nb), sys_tab, gtk_label_new("⚙️ System Prompt"));

    // Tab 3: Quick Guide
    GtkWidget* g_scroll = gtk_scrolled_window_new(nullptr, nullptr);
    gtk_scrolled_window_set_policy(reinterpret_cast<GtkScrolledWindow*>(g_scroll),
                                   GTK_POLICY_AUTOMATIC, GTK_POLICY_AUTOMATIC);
    GtkWidget* g_view = gtk_text_view_new();
    gtk_text_view_set_editable(reinterpret_cast<GtkTextView*>(g_view), 0);
    gtk_text_view_set_cursor_visible(reinterpret_cast<GtkTextView*>(g_view), 0);
    gtk_text_view_set_wrap_mode(reinterpret_cast<GtkTextView*>(g_view), GTK_WRAP_WORD_CHAR);
    gtk_style_context_add_class(gtk_widget_get_style_context(g_view), "guide-view");
    gtk_text_buffer_set_text(gtk_text_view_get_buffer(reinterpret_cast<GtkTextView*>(g_view)), kQuickGuide, -1);
    gtk_container_add(reinterpret_cast<GtkContainer*>(g_scroll), g_view);
    gtk_notebook_append_page(reinterpret_cast<GtkNotebook*>(nb), g_scroll, gtk_label_new("📖 Guide"));

    // Footer Status Bar
    GtkWidget* sbox = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 0);
    gtk_style_context_add_class(gtk_widget_get_style_context(sbox), "status-strip");
    g_app.status_label = gtk_label_new("Connecting to sFNX Race server...");
    gtk_label_set_xalign(reinterpret_cast<GtkLabel*>(g_app.status_label), 0.0f);
    gtk_box_pack_start(reinterpret_cast<GtkBox*>(sbox), g_app.status_label, 1, 1, 0);
    gtk_box_pack_end(reinterpret_cast<GtkBox*>(root), sbox, 0, 1, 0);

    // Restore recent history
    auto past = load_recent_history(12);
    {
        std::lock_guard<std::mutex> lk(g_app.mu);
        g_app.history = past;
        for (auto it = past.rbegin(); it != past.rend(); ++it) {
            if (it->role == "assistant") { g_app.last_reply = it->content; break; }
        }
    }
    append_chat_markup(
        "<b>⚡ sFNX Pascal GP102 Race — Portable Linux GUI</b>\n"
        "<span size=\"small\">Endpoint: <tt>http://" + g_app.cfg.host + ":" + std::to_string(g_app.cfg.port) +
        "</tt> · Browser UI also live at that URL.</span>\n\n");
    for (const auto& m : past) {
        char* esc = g_markup_escape_text(m.content.c_str(), -1);
        append_chat_markup(std::string(m.role == "user" ? "<b>You:</b> " : "<b>Assistant:</b> ") + esc + "\n\n");
        g_free(esc);
    }

    gtk_widget_show_all(g_app.window);
    if (g_app.sidecar.root_box) gtk_widget_hide(g_app.sidecar.root_box);
    gtk_widget_grab_focus(g_app.input_view);

    on_telemetry_tick(nullptr);
    g_timeout_add(2500, on_telemetry_tick, nullptr);
    g_timeout_add(1000, on_bus_tick, nullptr);
    gtk_main();
    return 0;
}
