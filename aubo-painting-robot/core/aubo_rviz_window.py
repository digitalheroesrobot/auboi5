"""Locate and verify only the owned RViz native X11 window.

The application never embeds an arbitrary window based on title alone. RViz
(Humble/Qt5) and the Qt6 GUI run on X11/XWayland; native Wayland cannot embed
foreign windows. X11 tools are invoked without a shell, with bounded timeouts.
"""
import re
import shutil
import subprocess
import time

_XID=re.compile(r"0x[0-9a-fA-F]+")
_PID=re.compile(r"^_NET_WM_PID(?:\([^)]*\))?\s*=\s*(\d+)\s*$",re.M)
_PARENT=re.compile(r"^\s*Parent window id:\s*(0x[0-9a-fA-F]+)",re.M)


def requirements():
    missing=[name for name in ("xprop","xwininfo","xdotool") if shutil.which(name) is None]
    if missing:raise RuntimeError("RViz embedding requires X11 utilities: "+", ".join(missing)+
                                  ". Install Ubuntu x11-utils xdotool and restart.")


def _read(*args):
    try:
        result=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                              text=True,timeout=.7,check=False)
        return result.stdout if result.returncode==0 else ""
    except (OSError,subprocess.TimeoutExpired):
        return ""


def window_candidates(read=_read):
    listing=read("xprop","-root","_NET_CLIENT_LIST")
    # A WM without EWMH (e.g. a minimal X11 session) still has a window tree.
    if "_NET_CLIENT_LIST" in listing and "=" in listing:
        ids=_XID.findall(listing.split("=",1)[1])
    elif "#" in listing:
        ids=_XID.findall(listing.split("#",1)[1])
    else:
        listing=read("xwininfo","-root","-tree")
        ids=re.findall(r"^\s+(0x[0-9a-fA-F]+)\s",listing,re.M)
    return list(dict.fromkeys(int(w,16) for w in ids if int(w,16)>0))[:256]


def owned_main_window(pid,read=_read):
    """Return one uniquely identified RViz client window, never a splash/dialog."""
    if not isinstance(pid,int) or pid<=0:raise ValueError("Invalid RViz process ID")
    found=[]
    deadline=time.monotonic()+2.
    for xid in window_candidates(read):
        if time.monotonic()>deadline:return None
        props=read("xprop","-id",hex(xid),"_NET_WM_PID","_NET_WM_NAME","WM_NAME","_NET_WM_WINDOW_TYPE")
        match=_PID.search(props)
        if match is None or int(match.group(1))!=pid:continue
        # RViz may show a splash or error dialog while the render window is
        # initializing; never embed one of those even if the PID matches.
        types=[line for line in props.splitlines() if line.startswith("_NET_WM_WINDOW_TYPE")]
        if any(any(value in line for value in ("_DIALOG","_SPLASH","_UTILITY","_MENU","_TOOLTIP")) for line in types):
            continue
        names=[line for line in props.splitlines()
               if line.startswith(("WM_NAME(","_NET_WM_NAME(")) and "=" in line]
        if not any("rviz" in line.split("=",1)[1].lower() for line in names):continue
        found.append(xid)
    return found[0] if len(found)==1 else None


def is_descendant(window,ancestor,read=_read):
    """Confirm native X11 reparenting, rather than trusting a Qt placeholder."""
    if not isinstance(window,int) or not isinstance(ancestor,int) or window<=0 or ancestor<=0 or window==ancestor:
        return False
    seen={window}
    deadline=time.monotonic()+1.
    for _ in range(16):
        if time.monotonic()>deadline:return False
        match=_PARENT.search(read("xwininfo","-id",hex(window),"-tree"))
        if match is None:return False
        parent=int(match.group(1),16)
        if parent==ancestor:return True
        if parent==0 or parent in seen:return False
        seen.add(parent);window=parent
    return False

def direct_parent(window,read=_read):
    match=_PARENT.search(read("xwininfo","-id",hex(window),"-tree"))
    return int(match.group(1),16) if match else None


def owned_window_id(window,pid,read=_read):
    """Validate the XID explicitly reported by the owned Qt5 host."""
    if not isinstance(window,int) or window<=0 or not isinstance(pid,int) or pid<=0:
        return False
    props=read("xprop","-id",hex(window),"_NET_WM_PID")
    match=_PID.search(props)
    return match is not None and int(match.group(1))==pid


def _command(*args):
    try:
        result=subprocess.run(args,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                              timeout=.7,check=False)
        return result.returncode==0
    except (OSError,subprocess.TimeoutExpired):
        return False


def fit_child(window,width,height,command=_command):
    """Resize a native X11 child in physical display pixels."""
    return (command("xdotool","windowsize",hex(window),str(max(1,width)),str(max(1,height)))
            and command("xdotool","windowmove",hex(window),"0","0"))


def reparent_child(window,parent,pid,width,height,read=_read,command=_command):
    """Direct X11 embedding (the working OpenArmX approach). Never trust title."""
    if parent<=0 or parent==window or not owned_window_id(window,pid,read):
        return False
    if direct_parent(window,read)!=parent:
        if not command("xdotool","windowreparent",hex(window),hex(parent)):
            return False
    if not fit_child(window,width,height,command):
        return False
    if not command("xdotool","windowmap",hex(window)):
        return False
    return direct_parent(window,read)==parent


def child_visible(window,parent,width,height,read=_read):
    if direct_parent(window,read)!=parent:return False
    info=read("xwininfo","-id",hex(window))
    w=re.search(r"Width:\s*(\d+)",info)
    h=re.search(r"Height:\s*(\d+)",info)
    return bool(w and h and "Map State: IsViewable" in info
                and abs(int(w.group(1))-width)<=4 and abs(int(h.group(1))-height)<=4)
