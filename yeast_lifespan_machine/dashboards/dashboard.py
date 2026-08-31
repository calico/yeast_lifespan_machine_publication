import streamlit as st
import numpy as np
import json
import datetime
import base64
import logging
import os
import pytz
import re
import sys
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from django.utils import timezone
from django.db import connection, connections

logger = logging.getLogger(__name__)


def get_user_email():
    """Return the current user's email, or None.

    The public/local release does not sit behind an identity-aware proxy, so
    there is no authenticated user by default. Set ``LOCAL_EMAIL`` to attribute
    dashboard actions to a specific address; otherwise this returns None.
    """
    return os.getenv("LOCAL_EMAIL") or None


def current_user_email():
    if "user_email" not in st.session_state:
        st.session_state.user_email = get_user_email()
    return st.session_state.user_email

# --- 1. YLM SETUP ---
sys.path.append('/app') 
import yeast_lifespan_machine as ylm

try:
    connections.close_all()
except:
    pass

ylm.db.connect()
Models = ylm.db.models
from yeast_lifespan_machine.utils.zarr.access import open_image_reader
from yeast_lifespan_machine.utils import config as ylm_config

# --- 2. CONFIGURATION ---
DASHBOARD_TZ = pytz.timezone('US/Pacific')
EXPERIMENT_START_THRESHOLD = datetime.timedelta(days=1000 if ylm_config.LOCAL_DEV else 4)
RECENT_EXPERIMENT_DAYS = 1000 if ylm_config.LOCAL_DEV else 45
# GCS bucket for zarr arrays. Generic placeholder; override via the ZARR_BUCKET
# config key.
ZARR_BUCKET = ylm_config.CONFIG.get("ZARR_BUCKET") or "example-ylm-zarr-bucket"
CACHE_BYTES = 1 * 1024**3  # 1 GB cache for zarr access

# --- 3. STYLE HELPERS ---
def get_scope_name_markdown(scope_name):
    name_lower = scope_name.lower()
    color_map = {
        'red': '#d32f2f', 'blue': '#1976d2', 'green': '#388e3c',
        'yellow': '#fbc02d', 'black': '#000000'
    }
    text_color = None
    for color_key, hex_val in color_map.items():
        if color_key in name_lower:
            text_color = hex_val
            break
    if text_color:
        return f'<h3 style="color: {text_color}; margin-top: 0;">🔭 {scope_name}</h3>'
    return f'<h3 style="margin-top: 0;">🔭 {scope_name}</h3>'

def render_timeline_bar(status_list):
    """
    Renders a custom HTML multi-colored progress bar.
    status_list: list of color strings ('green', 'orange', 'red', 'gray', etc.)
    """
    if not status_list:
        return ""
    
    # CSS Mapping for our logical colors to hex
    color_hex = {
        'gray': '#e0e0e0',      # Future
        'green': '#4caf50',     # OK
        'orange': '#ff9800',    # Exceptions
        'yellow': '#ffeb3b',    # Minor Delay
        'red': '#f44336'        # Major Delay
    }
    
    # Build HTML segments
    segments = []
    total = len(status_list)
    
    for color in status_list:
        hex_code = color_hex.get(color, '#e0e0e0')
        # Flex-grow: 1 ensures they share width equally
        segments.append(
            f'<div style="background-color: {hex_code}; flex-grow: 1; height: 100%;" title="{color}"></div>'
        )
    
    segments_html = "".join(segments)
    
    return f"""
    <div style="
        display: flex; 
        width: 100%; 
        height: 12px; 
        border-radius: 6px; 
        overflow: hidden; 
        margin-top: 5px; 
        margin-bottom: 10px;
        background-color: #f0f0f0;">
        {segments_html}
    </div>
    """

# --- 4. DATA HELPERS ---
def string_to_array(byte_string):
    try:
        buffer = BytesIO(base64.decodebytes(byte_string.encode("ascii")))
        data = np.load(buffer)
        for k, v in data.items():
            return v
    except Exception:
        return None

def get_total_timepoints(exp_config):
    if exp_config.num_timepoints > 0:
        return exp_config.num_timepoints
    if exp_config.img_to_bool:
        arr = string_to_array(exp_config.img_to_bool)
        if arr is not None and len(arr.shape) == 4:
            return arr.shape[3]
    return 0

def get_experiment_schedule(exp_config):
    """
    Returns the schedule array (minutes for each TP) or None.
    """
    if not exp_config.img_to_time_offset:
        return None
    arr = string_to_array(exp_config.img_to_time_offset)
    if arr is None:
        return None
    # Assuming uniform time across positions/channels, take slice [0,0,0,:]
    # This returns a 1D array of expected minutes for each timepoint
    return arr[0, 0, 0, :]

def calculate_timeline_colors(updates, start_time, schedule_minutes, total_tps):
    """
    Analyzes the full history to color-code each timepoint.
    """
    # 1. Initialize all as GRAY (future)
    colors = ['gray'] * total_tps
    
    if not start_time or schedule_minutes is None:
        return colors

    # 2. Map updates to timepoints
    # We scan messages for "Timepoint X ..." to map timestamps to TPs
    tp_events = {} # {tp_idx: {'start_ts': datetime, 'has_exception': False}}
    
    # Pre-process updates into a lookup dict
    # Updates are ordered newest -> oldest in the input list usually, 
    # but let's iterate carefully.
    
    # Regex to capture "Timepoint <digits>"
    tp_pattern = re.compile(r"Timepoint (\d+)")
    
    # We iterate chronologically (oldest -> newest)
    sorted_updates = sorted(updates, key=lambda x: x.timestamp)
    
    current_tp = -1
    
    for u in sorted_updates:
        msg = u.message
        
        # Check for TP change
        match = tp_pattern.search(msg)
        if match:
            tp_idx = int(match.group(1))
            current_tp = tp_idx
            if tp_idx not in tp_events:
                tp_events[tp_idx] = {'start_ts': u.timestamp, 'has_exception': False}
        
        # Check for exceptions in the CURRENT context
        if "Exceptions since last message" in msg and current_tp != -1:
            # If an exception report comes in, tag the current (or just finished) TP
            if current_tp in tp_events:
                tp_events[current_tp]['has_exception'] = True

    # 3. Calculate status for each TP found
    for tp_idx in range(total_tps):
        if tp_idx not in tp_events:
            # If we haven't seen a message for this TP yet, leave it gray
            continue
            
        event = tp_events[tp_idx]
        actual_ts = event['start_ts']
        has_exception = event['has_exception']
        
        # Determine Color Logic
        if has_exception:
            colors[tp_idx] = 'orange'
            continue
            
        # Calculate Delay
        # Expected time = Start Time + Schedule Minutes[tp_idx]
        if tp_idx < len(schedule_minutes):
            sched_min = float(schedule_minutes[tp_idx])
            expected_ts = start_time + datetime.timedelta(minutes=sched_min)
            
            # Diff in minutes
            delay = (actual_ts - expected_ts).total_seconds() / 60.0
            
            if delay > 45:
                colors[tp_idx] = 'red'
            elif delay > 30:
                colors[tp_idx] = 'yellow'
            else:
                colors[tp_idx] = 'green'
        else:
            # Fallback if schedule array is shorter than TP count
            colors[tp_idx] = 'green'

    return colors

def get_status_info(last_update, minutes_since, is_acquired):
    msg = last_update.message if last_update else "No Data"
    if last_update is None: return "⚪", "gray", "IDLE"
    if is_acquired or "Experiment Completed" in msg: return "🟢", "green", "COMPLETED"
    if minutes_since > 60: return "🔴", "red", "STALE / OFFLINE"
    if "Exceptions since last message:" in msg: return "🟠", "orange", "EXCEPTIONS"
    if "DELAYED" in msg:
        match = re.search(r'\((\d+)\s*minutes behind schedule\)', msg)
        if match and int(match.group(1)) > 45: return "🟠", "orange", "DELAYED"
    if "paused" in msg.lower() or "stopped" in msg.lower(): return "🟡", "yellow", "PAUSED/STOPPED"
    return "🔵", "blue", "RUNNING"

def parse_progress(last_file_written_json, total_timepoints, is_acquired, status_msg=""):
    if is_acquired or "Experiment Completed" in status_msg:
        return total_timepoints, 100
    try:
        if not last_file_written_json: return 0, 0
        idxs = json.loads(last_file_written_json)
        current_t = idxs[0]
        if total_timepoints > 0:
            percent = min(100, int((current_t / total_timepoints) * 100))
            return current_t, percent
    except: pass
    return 0, 0

def load_from_zarr(experiment_name, num_positions=24, max_t=None):
    """
    Attempt to load latest timepoints from Zarr array in GCS.

    Returns:
        tuple: (img_stack, pos_indexes, t_indexes, z_indexes) or (None, None, None, None)
    """
    zarr_path = f"gs://{ZARR_BUCKET}/{experiment_name}.ome.zarr"

    try:
        # 7-D reader with the (M, P_per_M, T, Z, C, Y, X) interface. Works for
        # both the legacy single-array layout and the new OME-HCS plate layout.
        # Level 1 = 8× downsample.
        data = open_image_reader(zarr_path, level=1, max_cache_bytes=CACHE_BYTES)

        # Expected shape: (microfluidics_channels, positions_per_channel, timepoints, z, channel, y, x)
        shape = data.shape
        print(f"Zarr shape (M, P_per_M, T, Z, C, Y, X): {shape}")

        M, P_per_M, T, Z, C, Y, X = shape
        p_within_channel = 4  # Position within each microfluidics channel
        if p_within_channel >= P_per_M:
            p_within_channel = 0
            print(f"Warning: position {p_within_channel} not available, using position 0")

        # Find the latest timepoint with actual data
        # Start from the end and work backwards, checking if data exists
        latest_t = -1
        max_t = min(max_t, T - 1) if max_t is not None else T - 1
        z_idx = min(1, Z - 1)
        c_idx = 0

        # Check from the end backwards to find the first timepoint with data.
        # Probe a SINGLE well (microfluidics channel 0). In the HCS layout each
        # leading-axis element is a separate on-disk array, so a full `[:, ...]`
        # slice would open/read every channel per timepoint just to answer a
        # yes/no; one well is enough since acquisition writes all wells per t.
        for t in range(max_t, -1, -1):
            try:
                sample = data[0, p_within_channel, t, z_idx, c_idx, 0:10, 0:10]
                # If we can read it and it's not all zeros, we have data
                if np.any(sample > 0):
                    latest_t = t
                    break
            except:
                continue

        if latest_t < 0:
            print("No timepoints with data found in Zarr")
            return None, None, None, None

        print(f"Latest timepoint with data: {latest_t} / {max_t}")



        # Load the image stack
        img_stack = []
        t_indexes = []
        z_indexes = []
        pos_indexes = []  # Will be absolute position indices for compatibility

        for m in range(min(M, num_positions)):
            # Load from microfluidics channel m, position p_within_channel
            img = data[m, p_within_channel, latest_t, z_idx, c_idx, :, :]
            img_stack.append(np.array(img))
            t_indexes.append(latest_t)
            z_indexes.append(z_idx)
            # Convert back to absolute position index for display
            pos_abs = m * P_per_M + p_within_channel
            pos_indexes.append(pos_abs)

        img_stack = np.array(img_stack)
        print(f"Loaded {len(img_stack)} images from Zarr at timepoint {latest_t}")
        print(f"Sampled position {p_within_channel} from microfluidics channels 0-{len(img_stack)-1}")

        return img_stack, pos_indexes, t_indexes, z_indexes

    except FileNotFoundError:
        # Zarr array doesn't exist yet - this is normal for new experiments
        print(f"Zarr array not found: {zarr_path}")
        return None, None, None, None
    except Exception as e:
        # Actual error - log it
        print(f"Error loading from Zarr: {type(e).__name__}: {e}")
        return None, None, None, None

# --- 4b. REMOTE ACQUISITION CONTROL HELPERS ---
def is_experiment_paused(exp_config):
    """Check if the experiment has an unmatched pause intervention.

    Returns True if the most recent ``remote_acquisition_control``
    intervention has action ``pause``.
    """
    interventions = (
        Models.Intervention.objects
        .filter(
            experiment=exp_config,
            update_type__name='remote_acquisition_control',
        )
        .order_by('id')
    )
    last_action = None
    for i in interventions:
        try:
            last_action = json.loads(i.data).get('action')
        except (json.JSONDecodeError, AttributeError):
            continue
    return last_action == 'pause'

# --- 5. DATA FETCHING ---
def get_scope_data():
    try:
        all_scopes = Models.Scope.objects.all()
    except Exception as e:
        st.error(f"Database connection failed: {e}")
        return []

    scope_list = []
    cutoff_date = timezone.now() - datetime.timedelta(days=RECENT_EXPERIMENT_DAYS)
    
    for scope in all_scopes:
        data = {
            'scope': scope,
            'latest_exp': None,
            'last_update': None,
            'first_update': None,
            'recent_history': [],
            'all_updates': [], # Added for timeline
            'minutes_since': float('inf'), 
            'sort_key': float('inf'),
            'schedule_minutes_arr': None, # Changed from total minutes to full array
            'total_timepoints': 0 
        }
        
        latest_exp = Models.ExperimentConfig.objects.filter(scope=scope).order_by('-id').first()
        if not latest_exp: continue 
        
        # Quick check for staleness
        last_check = Models.ExperimentStatusUpdate.objects.filter(experiment=latest_exp).order_by('-timestamp').last()
        if not last_check or last_check.timestamp < cutoff_date: continue

        data['latest_exp'] = latest_exp
        data['total_timepoints'] = get_total_timepoints(latest_exp)
        
        # Fetch ALL updates for timeline reconstruction
        # We order by timestamp for easy processing
        all_updates = list(Models.ExperimentStatusUpdate.objects.filter(experiment=latest_exp).order_by('timestamp'))
        data['all_updates'] = all_updates
        
        if all_updates:
            # Last update is the last one in the chronological list
            data['last_update'] = all_updates[-1]
            
            # Recent history (reverse order for display)
            data['recent_history'] = all_updates[::-1][:5]
            
            # Find start update
            # Search chronologically for the first "Start" message
            start_update = next((u for u in all_updates if "Experiment Started" in u.message), None)
            data['first_update'] = start_update
            
            # Get Schedule Array
            data['schedule_minutes_arr'] = get_experiment_schedule(latest_exp)

            now = timezone.now()
            diff = now - all_updates[-1].timestamp
            minutes_since = int(diff.total_seconds() / 60)
            data['minutes_since'] = minutes_since
            data['sort_key'] = minutes_since

            # Check if stop monitoring is available
            threshold = now - EXPERIMENT_START_THRESHOLD
            has_recent_start = any(
                'Timepoint 0 STARTED' in u.message and u.timestamp >= threshold
                for u in all_updates
            )
            has_stop_monitoring = any('STOP MONITORING' in u.message for u in all_updates)
            data['can_stop_monitoring'] = has_recent_start and not has_stop_monitoring
        
        scope_list.append(data)
    
    scope_list.sort(key=lambda x: x['sort_key'])
    return scope_list

# --- 6. STREAMLIT UI ---
st.set_page_config(page_title="YLM Dashboard", layout="wide", page_icon="🔬")

col1, col2 = st.columns([6,1])
with col1:
    st.title("🔬 YLM Dashboard")
with col2:
    if st.button("🔄 Refresh"):
        st.rerun()

sorted_scopes = get_scope_data()
connections.close_all()

if not sorted_scopes:
    st.warning("No active scopes found in the last 45 days.")

cols = st.columns(3)
image_load_queue = [] 

for i, item in enumerate(sorted_scopes):
    scope = item['scope']
    latest_exp = item['latest_exp']
    last_update = item['last_update']
    minutes_since = item['minutes_since']
    total_tps = item['total_timepoints']
    
    with cols[i % 3]:
        with st.container(border=True):
            st.markdown(get_scope_name_markdown(scope.name), unsafe_allow_html=True)
            if not latest_exp:
                st.info("No experiment history.")
                continue
            
            icon, color, status_text = get_status_info(last_update, minutes_since, latest_exp.acquired)
            try:
                _is_faulted = latest_exp.is_safety_faulted()
            except Exception:
                _is_faulted = False
            if _is_faulted:
                icon, color, status_text = "🚨", "red", "SAFETY FAULT"

            st.markdown(f"**{latest_exp.name}**")
            st.markdown(f"Status: {icon} **{status_text}**")
            st.markdown(f"Owner: `{latest_exp.owner_email}`")
            
            if last_update:
                st.caption(f"Last message: {minutes_since} mins ago")
                
                # Standard Progress Bar
                cur_t, pct = parse_progress(last_update.last_file_written, total_tps, latest_exp.acquired, last_update.message)
                st.progress(pct / 100)
                
                # --- NEW TIMELINE BAR ---
                if item['first_update'] and item['schedule_minutes_arr'] is not None:
                    timeline_colors = calculate_timeline_colors(
                        item['all_updates'],
                        item['first_update'].timestamp,
                        item['schedule_minutes_arr'],
                        total_tps
                    )
                    st.markdown(render_timeline_bar(timeline_colors), unsafe_allow_html=True)
                # ------------------------

                eta_str = None
                if (status_text in ["RUNNING", "DELAYED", "EXCEPTIONS"]) and item['first_update'] and item['schedule_minutes_arr'] is not None:
                    total_min = int(np.max(item['schedule_minutes_arr']))
                    finish_utc = item['first_update'].timestamp + datetime.timedelta(minutes=total_min)
                    eta_str = finish_utc.astimezone(DASHBOARD_TZ).strftime('%a %b %d, %I:%M %p')

                progress_text = f"Timepoint: {cur_t} / {total_tps}"
                if eta_str:
                    st.markdown(f"**Est. Finish:** {eta_str}")
                st.caption(progress_text)

                with st.expander("Recent Logs", expanded=False):
                    for update in item['recent_history']:
                        local_dt = update.timestamp.astimezone(DASHBOARD_TZ)
                        st.text(f"[{local_dt.strftime('%H:%M')}] {update.message}")
                
                # Stop Monitoring button
                if item.get('can_stop_monitoring', False):
                    if st.button("🛑 Stop Monitoring", key=f"stop_{scope.name}", type="secondary"):
                        latest_exp.stop_monitoring()
                        st.success("Stop monitoring signal sent.")
                        st.rerun()

                # Remote Pause / Resume / Emergency Stop controls
                if status_text in ("RUNNING", "DELAYED", "EXCEPTIONS", "PAUSED/STOPPED"):
                    currently_paused = is_experiment_paused(latest_exp)
                    currently_faulted = latest_exp.is_safety_faulted()

                    if currently_faulted:
                        st.error("🚨 **SAFETY FAULT** — Pressures dropped to 0. Acquisition script must be restarted manually at the instrument.")
                    else:
                        pause_col, resume_col, fault_col = st.columns(3)
                        with pause_col:
                            with st.popover("⏸️ Pause", disabled=currently_paused):
                                confirm = st.text_input(
                                    "Type **PAUSE** to confirm",
                                    key=f"pause_confirm_{scope.name}",
                                )
                                if st.button("Confirm Pause", key=f"pause_btn_{scope.name}", disabled=(confirm != "PAUSE")):
                                    latest_exp.pause_acquisition(extra_data={"user": current_user_email()})
                                    st.success("Pause signal sent.")
                                    st.rerun()
                        with resume_col:
                            with st.popover("▶️ Resume", disabled=not currently_paused):
                                confirm = st.text_input(
                                    "Type **RESUME** to confirm",
                                    key=f"resume_confirm_{scope.name}",
                                )
                                if st.button("Confirm Resume", key=f"resume_btn_{scope.name}", disabled=(confirm != "RESUME")):
                                    latest_exp.resume_acquisition(extra_data={"user": current_user_email()})
                                    st.success("Resume signal sent.")
                                    st.rerun()
                        with fault_col:
                            with st.popover("🚨 E-Stop"):
                                st.warning("This will drop all pressures to 0 and permanently stop the acquisition. The script must be restarted manually.")
                                confirm = st.text_input(
                                    "Type **STOP** to confirm",
                                    key=f"fault_confirm_{scope.name}",
                                )
                                if st.button("Confirm E-Stop", key=f"fault_btn_{scope.name}", type="primary", disabled=(confirm != "STOP")):
                                    latest_exp.safety_fault_acquisition(extra_data={"user": current_user_email()})
                                    st.error("Safety fault signal sent. Pressures will be dropped to 0.")
                                    st.rerun()

                with st.expander("📸 Latest Capture", expanded=True):
                    placeholder = st.empty()
                    placeholder.text("⏳ Queued for loading...")
                    image_load_queue.append({
                        'placeholder': placeholder,
                        'exp_name': latest_exp.name,
                        'last_file_written': last_update.last_file_written,
                        'status_text': status_text,
                        'total_tps': total_tps,
                        'cur_t': cur_t
                    })
            else:
                st.write("Experiment created, waiting for start...")

# --- DEFERRED LOADING ---
if image_load_queue:
    for task in image_load_queue:
        with task['placeholder'].container():
            try:
                # Load from Zarr
                print(f"Attempting to load from Zarr for {task['exp_name']}...")
                img_stack, pos_indexes, t_indexes, z_indexes = load_from_zarr(task['exp_name'], max_t=task.get('cur_t'))
                if img_stack is not None and len(img_stack) > 0:
                    frames = []
                    try: font = ImageFont.truetype("arial.ttf", 60)
                    except: font = ImageFont.load_default(60)
                    
                    s_min, s_max = np.min(img_stack), np.percentile(img_stack, 99)
                    for i, frame in enumerate(img_stack):
                        norm = (frame.astype(float) - s_min) / (s_max - s_min) * 255.0 if s_max > s_min else frame.astype(float)*0
                        norm = np.clip(norm, 0, 255).astype(np.uint8)
                        pil = Image.fromarray(norm.astype('uint8')).convert('RGB').resize((512, 512))
                        p = pos_indexes[i]
                        t = t_indexes[i]
                        ch = pos_indexes[i] // 9 + 1
                        z = z_indexes[i]
                        ImageDraw.Draw(pil).text((10, 10), f"Ch {ch} @ t{t} @ z{z}", fill=(255, 255, 255), font=font)
                        frames.append(pil.convert('P', palette=Image.ADAPTIVE))
                    
                    if len(frames) > 1:
                        buf = BytesIO()
                        frames[0].save(buf, format='GIF', save_all=True, append_images=frames[1:], duration=800, loop=0, disposal=2)
                        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                        st.markdown(f'<img src="data:image/gif;base64,{b64}" style="width:100%; border-radius: 5px;">', unsafe_allow_html=True)
                    else:
                        st.image(frames[0], caption=f"T{t_idx}", use_container_width=True)
                else:
                    st.info("📦 Zarr preview not yet available. Images will appear once processing completes.")
            except Exception as e:
                st.write(f"⚠️ Preview unavailable: {e}")