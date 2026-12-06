#!/usr/bin/env bash
# ============================================================
#  PRNU Detector — deploy-скрипт для Ubuntu
# ------------------------------------------------------------
#  Использование:
#    sudo ./deploy.sh install       [--source DIR]   # установка "с нуля"
#    sudo ./deploy.sh update        [--source DIR]   # обновить файлы + рестарт
#    sudo ./deploy.sh nginx-install [--no-tls]       # nginx :80[:443] → :5000
#    sudo ./deploy.sh nginx-remove                   # снять nginx, вернуть :5000
#    sudo ./deploy.sh restart                        # перезапуск
#    sudo ./deploy.sh stop                           # остановка
#    sudo ./deploy.sh start                          # запуск
#    sudo ./deploy.sh status                         # статус + проверка HTTP
#    sudo ./deploy.sh uninstall                      # остановить + снести всё
# ============================================================
set -euo pipefail

# ------------------------------ конфиг ------------------------------
APP_NAME="prnu-detector"
APP_USER="prnu"
INSTALL_DIR="/opt/prnu-detector"
SERVICE_NAME="prnu-detector"
ENV_FILE="/etc/${SERVICE_NAME}.env"
PORT=5000
PYTHON_BIN="python3"

NGINX_SITE="/etc/nginx/sites-available/$SERVICE_NAME"
NGINX_LINK="/etc/nginx/sites-enabled/$SERVICE_NAME"
NGINX_SSL_DIR="/etc/nginx/ssl"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_DIR="$SCRIPT_DIR"

RED=$'\e[31m'; GRN=$'\e[32m'; YEL=$'\e[33m'; BLU=$'\e[34m'; NC=$'\e[0m'
log()  { echo "${BLU}[*]${NC} $*"; }
ok()   { echo "${GRN}[✓]${NC} $*"; }
warn() { echo "${YEL}[!]${NC} $*"; }
err()  { echo "${RED}[✗]${NC} $*" >&2; }

need_root() { [[ $EUID -eq 0 ]] || { err "Запускайте через sudo."; exit 1; }; }
confirm()   { local a; read -r -p "$1 [y/N] " a || true; [[ "$a" =~ ^[Yy]$ ]]; }
usage()     { sed -n '4,17p' "$0" | sed 's/^# \{0,1\}//'; exit 0; }

nginx_enabled() {
  [[ -L "$NGINX_LINK" || -f "$NGINX_LINK" ]] && command -v nginx >/dev/null
}

# ------------------------ проверка порта -------------------------
check_port() {
  local port="$1"
  command -v ss >/dev/null || { warn "ss не найден, пропускаю"; return 0; }

  local line pid
  line=$(ss -tlnp 2>/dev/null | awk -v p=":$port\$" 'NR>1 && $4 ~ p' || true)
  if [[ -z "$line" ]]; then ok "Порт $port свободен"; return 0; fi

  err "Порт $port занят:"; echo "$line"
  pid=$(echo "$line" | grep -oP 'pid=\K[0-9]+' | head -1 || true)
  [[ -z "$pid" ]] && { err "Не удалось определить PID"; exit 1; }

  echo; echo "Процесс:"; ps -p "$pid" -o pid=,user=,cmd= || true

  if confirm "Завершить процесс $pid и освободить порт $port?"; then
    kill "$pid" 2>/dev/null || true; sleep 2
    kill -0 "$pid" 2>/dev/null && { warn "SIGKILL"; kill -9 "$pid" 2>/dev/null || true; sleep 1; }
    if ss -tlnp 2>/dev/null | awk -v p=":$port\$" 'NR>1 && $4 ~ p' | grep -q .; then
      err "Порт всё ещё занят"; exit 1
    fi
    ok "Порт $port освобождён"
  else
    err "Порт $port занят"; exit 1
  fi
}

# ------------------------ зависимости ---------------------------
install_deps() {
  log "Установка системных пакетов..."
  apt-get update -qq
  apt-get install -y --no-install-recommends \
    python3 python3-venv python3-pip python3-dev \
    ffmpeg rsync curl ca-certificates
  ok "Системные зависимости установлены"
}

ensure_user() {
  if id "$APP_USER" &>/dev/null; then
    log "Пользователь $APP_USER уже существует"
  else
    log "Создаю системного пользователя $APP_USER"
    useradd --system --home-dir "$INSTALL_DIR" \
            --shell /usr/sbin/nologin --no-create-home "$APP_USER"
  fi
}

# ------------------------ копирование файлов ---------------------
copy_files() {
  local src="$1"
  [[ -d "$src" ]] || { err "Источник не найден: $src"; exit 1; }

  local required=(app.py image_analyzer.py dashboard.py reference_stats.json)
  local missing=()
  for f in "${required[@]}"; do [[ -f "$src/$f" ]] || missing+=("$f"); done
  (( ${#missing[@]} > 0 )) && { err "В источнике нет: ${missing[*]}"; exit 1; }

  log "Копирование: $src → $INSTALL_DIR"
  mkdir -p "$INSTALL_DIR"
  rsync -a --delete \
    --exclude 'venv' --exclude '.venv' --exclude 'data' --exclude '.git' \
    --exclude '__pycache__' --exclude '*.pyc' --exclude '.idea' --exclude '.vscode' \
    "$src"/ "$INSTALL_DIR"/
  chown -R "$APP_USER:$APP_USER" "$INSTALL_DIR"
  ok "Файлы скопированы"
}

ensure_requirements() {
  local rf="$INSTALL_DIR/requirements.txt"
  if [[ ! -f "$rf" ]]; then
    log "Создаю requirements.txt"
    cat > "$rf" <<'EOF'
Flask>=3.0
Pillow>=10.0
numpy>=1.24
scipy>=1.10
PyWavelets>=1.4
gunicorn>=21.0
EOF
    chown "$APP_USER:$APP_USER" "$rf"
  fi
}

ensure_data_dirs() {
  mkdir -p "$INSTALL_DIR"/data/{logs,crops,tmp,saved}
  chown -R "$APP_USER:$APP_USER" "$INSTALL_DIR/data"
}

setup_venv() {
  if [[ ! -d "$INSTALL_DIR/venv" ]]; then
    log "Создаю venv"
    sudo -u "$APP_USER" "$PYTHON_BIN" -m venv "$INSTALL_DIR/venv"
  fi
  log "pip install"
  sudo -u "$APP_USER" "$INSTALL_DIR/venv/bin/pip" install --upgrade pip wheel
  sudo -u "$APP_USER" "$INSTALL_DIR/venv/bin/pip" install -r "$INSTALL_DIR/requirements.txt"
  ok "Python-зависимости установлены"
}

# --------------------------- systemd -----------------------------
gen_secret() {
  "$PYTHON_BIN" -c 'import secrets; print(secrets.token_hex(32))' 2>/dev/null \
    || echo "dev-secret-$(date +%s)-change-me"
}

write_env_file() {
  [[ -f "$ENV_FILE" ]] && { log "EnvironmentFile уже есть"; return; }
  log "Создаю $ENV_FILE"
  cat > "$ENV_FILE" <<EOF
SECRET_KEY=$(gen_secret)
PRNU_DATA=$INSTALL_DIR/data
PRNU_REF=$INSTALL_DIR/reference_stats.json
EOF
  chmod 640 "$ENV_FILE"
  chown "root:$APP_USER" "$ENV_FILE"
}

# bind зависит от того, стоит ли nginx перед приложением:
#   nginx есть → gunicorn только на localhost
#   nginx нет  → gunicorn наружу (как в первый раз)
write_service() {
  local bind="0.0.0.0"
  nginx_enabled && bind="127.0.0.1"
  log "systemd unit: $SERVICE_NAME (bind=$bind:$PORT)"
  cat > "/etc/systemd/system/${SERVICE_NAME}.service" <<EOF
[Unit]
Description=PRNU Image Detector
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$APP_USER
Group=$APP_USER
WorkingDirectory=$INSTALL_DIR
Environment=PYTHONUNBUFFERED=1
EnvironmentFile=$ENV_FILE
ExecStart=$INSTALL_DIR/venv/bin/gunicorn \\
    -w 2 -b $bind:$PORT \\
    --timeout 120 \\
    --access-logfile - --error-logfile - \\
    app:app
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
  systemctl enable "$SERVICE_NAME" >/dev/null
}

# ---------------------- проверка работоспособности ---------------
check_service() {
  local url
  if nginx_enabled; then url="http://127.0.0.1/"; else url="http://127.0.0.1:$PORT/"; fi

  log "Проверка $url ..."
  local i
  for i in {1..15}; do
    if curl -sf "$url" >/dev/null 2>&1; then
      ok "Сервис отвечает на $url"
      local ip
      ip=$(hostname -I 2>/dev/null | awk '{print $1}')
      if [[ -n "$ip" ]]; then
        if nginx_enabled; then
          ok "Внешний адрес: http://$ip/"
        else
          ok "Внешний адрес: http://$ip:$PORT/"
        fi
      fi
      return 0
    fi
    sleep 1
  done
  err "Сервис не отвечает. Логи:"
  journalctl -u "$SERVICE_NAME" -n 60 --no-pager || true
  [[ -f /var/log/nginx/error.log ]] && { echo "--- nginx ---"; tail -20 /var/log/nginx/error.log; } || true
  return 1
}

# ============================ КОМАНДЫ =============================
cmd_install() {
  need_root
  local src="$SOURCE_DIR"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --source) src="$2"; shift 2 ;;
      *) err "Неизвестный аргумент: $1"; exit 1 ;;
    esac
  done

  if [[ -d "$INSTALL_DIR/venv" ]]; then
    warn "Похоже, приложение уже установлено в $INSTALL_DIR"
    confirm "Переустановить (data/ сохранится)?" || exit 0
    systemctl stop "$SERVICE_NAME" 2>/dev/null || true
  fi

  echo; log "=== 1/5  Порт $PORT ==="
  if systemctl is-active --quiet "$SERVICE_NAME" 2>/dev/null; then
    warn "Наш сервис запущен — останавливаю"; systemctl stop "$SERVICE_NAME"
  fi
  check_port "$PORT"

  echo; log "=== 2/5  Системные зависимости ==="
  install_deps

  echo; log "=== 3/5  Файлы и пользователь ==="
  ensure_user
  copy_files "$src"
  ensure_requirements
  ensure_data_dirs

  echo; log "=== 4/5  Python-окружение ==="
  setup_venv

  echo; log "=== 5/5  systemd ==="
  write_env_file
  write_service
  systemctl restart "$SERVICE_NAME"

  echo
  check_service || exit 1
  ok "Установка завершена."
  echo
  echo "Полезное:"
  echo "  journalctl -u $SERVICE_NAME -f"
  echo "  $0 status"
  echo "  $0 nginx-install      # поставить nginx на 80/443"
  echo "  $0 update             # обновить и перезапустить"
}

cmd_update() {
  need_root
  local src="$SOURCE_DIR"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --source) src="$2"; shift 2 ;;
      *) err "Неизвестный аргумент: $1"; exit 1 ;;
    esac
  done
  [[ -d "$INSTALL_DIR" ]] || { err "Не установлено."; exit 1; }

  copy_files "$src"
  ensure_requirements
  ensure_data_dirs
  log "Обновляю зависимости"
  sudo -u "$APP_USER" "$INSTALL_DIR/venv/bin/pip" install -r "$INSTALL_DIR/requirements.txt"

  # пересобрать unit на случай смены bind (например, после nginx-install)
  write_service
  log "Перезапуск"
  systemctl restart "$SERVICE_NAME"
  [[ -f "$NGINX_SITE" ]] && { nginx -t >/dev/null 2>&1 && systemctl reload nginx || true; }
  check_service || exit 1
  ok "Обновление завершено."
}

# --------------------------- nginx -------------------------------

# Найти и вынести из sites-enabled все посторонние default-конфиги.
# sites-enabled/* матчит и *.disabled — поэтому переименовывать внутри
# той же папки нельзя. Только перенос в sites-available (или удаление).
_evict_defaults() {
  shopt -s nullglob
  local f base
  for f in /etc/nginx/sites-enabled/default /etc/nginx/sites-enabled/default.disabled; do
    [[ -e "$f" ]] || continue
    base="$(basename "$f")"
    log "Убираю $f из sites-enabled"
    if [[ ! -e "/etc/nginx/sites-available/$base" ]]; then
      mv "$f" "/etc/nginx/sites-available/$base"
    else
      rm -f "$f"
    fi
  done
  shopt -u nullglob
}

# Диагностика: кто ещё слушает :80/:443 в конфигах nginx
_audit_listeners() {
  local n
  n=$(grep -RlE '^\s*listen\s+(\[::\]:)?80\b' /etc/nginx/sites-enabled/ 2>/dev/null \
      | grep -v "$NGINX_LINK" || true)
  if [[ -n "$n" ]]; then
    warn "На :80 претендуют и другие конфиги:"
    echo "$n" | sed 's/^/    /'
    warn "Ставлю наш сайт без default_server — дубликата быть не должно."
    warn "Если хотите почистить — просмотрите эти файлы."
  fi
}

cmd_nginx_install() {
  need_root

  local do_tls=1
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --no-tls) do_tls=0; shift ;;
      *) err "Неизвестный аргумент: $1"; exit 1 ;;
    esac
  done

  [[ -d "$INSTALL_DIR/venv" ]] || { err "Сначала install."; exit 1; }

  log "Установка nginx/openssl"
  apt-get update -qq
  apt-get install -y --no-install-recommends nginx openssl

  # --- SSL (self-signed, если нет домена) ---
  if (( do_tls )); then
    mkdir -p "$NGINX_SSL_DIR"
    if [[ ! -f "$NGINX_SSL_DIR/$SERVICE_NAME.crt" ]]; then
      log "Генерирую self-signed сертификат"
      openssl req -x509 -nodes -days 3650 -newkey rsa:2048 \
        -keyout "$NGINX_SSL_DIR/$SERVICE_NAME.key" \
        -out "$NGINX_SSL_DIR/$SERVICE_NAME.crt" \
        -subj "/CN=$SERVICE_NAME" 2>/dev/null
      chmod 600 "$NGINX_SSL_DIR/$SERVICE_NAME.key"
      ok "Сертификат: $NGINX_SSL_DIR/$SERVICE_NAME.crt"
    else
      log "Сертификат уже есть — переиспользую"
    fi
  fi

  # --- конфиг nginx ---
  log "Пишу конфиг $NGINX_SITE"
  {
    cat <<EOF
upstream prnu_backend {
    server 127.0.0.1:$PORT;
    keepalive 16;
}
EOF

    # HTTP server — БЕЗ default_server, чтобы не конфликтовать с любым
    # другим сайтом, претендующим на :80
    cat <<EOF

server {
    listen 80;
    listen [::]:80;
    server_name _;

    client_max_body_size 25m;
    access_log /var/log/nginx/${SERVICE_NAME}.access.log;
    error_log  /var/log/nginx/${SERVICE_NAME}.error.log;

    location / {
        proxy_pass http://prnu_backend;
        proxy_http_version 1.1;
        proxy_set_header Host              \$host;
        proxy_set_header X-Real-IP         \$remote_addr;
        proxy_set_header X-Forwarded-For   \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_read_timeout  120s;
        proxy_send_timeout  120s;
        proxy_connect_timeout 10s;
    }
}
EOF

    if (( do_tls )); then
      cat <<EOF

server {
    listen 443 ssl;
    listen [::]:443 ssl;
    http2 on;
    server_name _;

    client_max_body_size 25m;

    ssl_certificate     $NGINX_SSL_DIR/$SERVICE_NAME.crt;
    ssl_certificate_key $NGINX_SSL_DIR/$SERVICE_NAME.key;
    ssl_protocols       TLSv1.2 TLSv1.3;
    ssl_ciphers         HIGH:!aNULL:!MD5;

    access_log /var/log/nginx/${SERVICE_NAME}.access.log;
    error_log  /var/log/nginx/${SERVICE_NAME}.error.log;

    location / {
        proxy_pass http://prnu_backend;
        proxy_http_version 1.1;
        proxy_set_header Host              \$host;
        proxy_set_header X-Real-IP         \$remote_addr;
        proxy_set_header X-Forwarded-For   \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_read_timeout  120s;
        proxy_send_timeout  120s;
        proxy_connect_timeout 10s;
    }
}
EOF
    fi
  } > "$NGINX_SITE"

  ln -sf "$NGINX_SITE" "$NGINX_LINK"

  _evict_defaults
  _audit_listeners

  log "Проверяю конфиг nginx"
  if ! nginx -t; then
    err "Ошибка конфига nginx — выхожу без изменений"
    exit 1
  fi

  echo
  log "Переключаю gunicorn на 127.0.0.1:$PORT"
  write_service
  systemctl restart "$SERVICE_NAME"

  log "Запускаю nginx"
  systemctl enable nginx >/dev/null
  systemctl restart nginx

  if command -v ufw >/dev/null && ufw status 2>/dev/null | grep -q "Status: active"; then
    log "Открываю 80/443 в ufw"
    ufw allow 80/tcp
    ufw allow 443/tcp
  fi

  echo
  check_service || exit 1

  # доп. проверка: 5000 снаружи больше не виден
  local ip
  ip=$(hostname -I 2>/dev/null | awk '{print $1}')
  if ss -tlnp 2>/dev/null | grep -q "0.0.0.0:$PORT"; then
    warn "gunicorn всё ещё слушает 0.0.0.0:$PORT — проверь unit вручную"
  else
    ok "gunicorn слушает только 127.0.0.1:$PORT (снаружи 5000 закрыт)"
  fi

  echo
  ok "Готово."
  [[ -n "$ip" ]] && echo "  → http://$ip/"
  (( do_tls )) && echo "  → https://$ip/   (self-signed: браузер предупредит один раз)"
  echo
  echo "Когда появится домен — замени self-signed на Let's Encrypt:"
  echo "  apt install certbot python3-certbot-nginx"
  echo "  certbot --nginx -d your.domain"
}

# Снять nginx и вернуть gunicorn наружу на :5000
cmd_nginx_remove() {
  need_root
  confirm "Удалить nginx-сайт $APP_NAME и вернуть gunicorn на :$PORT?" || exit 0

  rm -f "$NGINX_LINK" "$NGINX_SITE"
  rm -f "$NGINX_SSL_DIR/$SERVICE_NAME.crt" "$NGINX_SSL_DIR/$SERVICE_NAME.key"
  rmdir "$NGINX_SSL_DIR" 2>/dev/null || true

  nginx -t >/dev/null 2>&1 && systemctl reload nginx || true

  write_service
  systemctl restart "$SERVICE_NAME"
  ok "nginx удалён, gunicorn снова на 0.0.0.0:$PORT"
}

cmd_start()   { need_root; systemctl start   "$SERVICE_NAME"; check_service; }
cmd_stop()    { need_root; systemctl stop    "$SERVICE_NAME"; ok "Сервис остановлен"; }
cmd_restart() { need_root; systemctl restart "$SERVICE_NAME"; check_service; }

cmd_status() {
  systemctl status "$SERVICE_NAME" --no-pager || true
  echo
  if nginx_enabled; then
    systemctl is-active nginx >/dev/null && ok "nginx активен" || err "nginx не активен"
  fi
  echo
  local url
  if nginx_enabled; then url="http://127.0.0.1/"; else url="http://127.0.0.1:$PORT/"; fi
  if curl -sf "$url" >/dev/null 2>&1; then
    ok "HTTP на $url отвечает"
    local ip; ip=$(hostname -I 2>/dev/null | awk '{print $1}')
    [[ -n "$ip" ]] && {
      if nginx_enabled; then echo "   → http://$ip/  /  https://$ip/";
      else echo "   → http://$ip:$PORT/"; fi
    }
  else
    err "HTTP не отвечает"
  fi
  echo; echo "Свежие логи:"
  journalctl -u "$SERVICE_NAME" -n 20 --no-pager || true
  [[ -f "/var/log/nginx/${SERVICE_NAME}.error.log" ]] && {
    echo "--- nginx ---"; tail -10 "/var/log/nginx/${SERVICE_NAME}.error.log"
  } || true
}

cmd_uninstall() {
  need_root
  confirm "Точно удалить $APP_NAME? Сервис будет остановлен." || exit 0

  log "Остановка и удаление сервиса"
  systemctl stop    "$SERVICE_NAME" 2>/dev/null || true
  systemctl disable "$SERVICE_NAME" 2>/dev/null || true
  rm -f "/etc/systemd/system/${SERVICE_NAME}.service"
  systemctl daemon-reload
  ok "Сервис удалён"

  if [[ -f "$NGINX_SITE" || -L "$NGINX_LINK" ]]; then
    if confirm "Удалить nginx-сайт для $APP_NAME?"; then
      rm -f "$NGINX_LINK" "$NGINX_SITE"
      rm -f "$NGINX_SSL_DIR/$SERVICE_NAME.crt" "$NGINX_SSL_DIR/$SERVICE_NAME.key"
      rmdir "$NGINX_SSL_DIR" 2>/dev/null || true
      nginx -t >/dev/null 2>&1 && systemctl reload nginx || true
      ok "nginx-сайт удалён"
    fi
  fi

  if confirm "Удалить каталог $INSTALL_DIR (включая data/)?"; then
    rm -rf "$INSTALL_DIR"
    ok "Каталог удалён"
  else
    warn "Каталог оставлен: $INSTALL_DIR"
  fi

  confirm "Удалить $ENV_FILE?" && rm -f "$ENV_FILE"
  if confirm "Удалить системного пользователя $APP_USER?"; then
    userdel "$APP_USER" 2>/dev/null || true
    ok "Пользователь удалён"
  fi
  ok "Удаление завершено."
}

# ============================ ДИСПЕТЧЕР ============================
case "${1:-}" in
  install)       shift; cmd_install       "$@" ;;
  update)        shift; cmd_update        "$@" ;;
  nginx-install) shift; cmd_nginx_install "$@" ;;
  nginx-remove)  shift; cmd_nginx_remove  "$@" ;;
  uninstall)     shift; cmd_uninstall     "$@" ;;
  start)         cmd_start ;;
  stop)          cmd_stop ;;
  restart)       cmd_restart ;;
  status)        cmd_status ;;
  ""|help|-h|--help) usage ;;
  *) err "Неизвестная команда: $1"; usage ;;
esac