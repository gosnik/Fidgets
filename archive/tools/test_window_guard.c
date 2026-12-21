// Test-process-only X11 policy: place normal windows on the chosen monitor and
// suppress activation requests. Used by run_test.py; never linked into the game.
#define _GNU_SOURCE
#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>
#include <xcb/xcb.h>
// Keep Chromium's GPU/renderer subprocesses free of the window interposer.
// The browser process retains the loaded library after removing it from its
// child environment. Preserve any preload that existed before the test policy.
__attribute__((constructor)) static void browser_child_environment(void) {
    if (!getenv("FIDGETS_TEST_BROWSER_MAIN"))
        return;
    const char *original = getenv("FIDGETS_TEST_ORIGINAL_PRELOAD");
    if (original && *original)
        setenv("LD_PRELOAD", original, 1);
    else
        unsetenv("LD_PRELOAD");
    unsetenv("FIDGETS_TEST_BROWSER_MAIN");
}
static int coordinate(const char *name) {
    const char *s = getenv(name);
    return s ? atoi(s) : 64;
}
static void place_xlib(Display *d, Window w) {
    XWindowAttributes a;
    if (!XGetWindowAttributes(d, w, &a) || a.override_redirect)
        return;
    Window root, parent, *children = NULL;
    unsigned count = 0;
    if (!XQueryTree(d, w, &root, &parent, &children, &count))
        return;
    if (children)
        XFree(children);
    if (parent != root)
        return;
    unsigned long zero = 0;
    XChangeProperty(d, w, XInternAtom(d, "_NET_WM_USER_TIME", False), XA_CARDINAL, 32, PropModeReplace,
                    (unsigned char *)&zero, 1);
    XWMHints *wm = XGetWMHints(d, w);
    XWMHints fresh = {0};
    if (!wm)
        wm = &fresh;
    wm->flags |= InputHint;
    wm->input = False;
    XSetWMHints(d, w, wm);
    if (wm != &fresh)
        XFree(wm);
    XSizeHints h = {0};
    long supplied = 0;
    XGetWMNormalHints(d, w, &h, &supplied);
    h.flags |= USPosition | PPosition;
    h.x = coordinate("FIDGETS_TEST_WINDOW_X");
    h.y = coordinate("FIDGETS_TEST_WINDOW_Y");
    XSetWMNormalHints(d, w, &h);
    XMoveWindow(d, w, h.x, h.y);
}
int XMapWindow(Display *d, Window w) {
    place_xlib(d, w);
    return ((int (*)(Display *, Window))dlsym(RTLD_NEXT, "XMapWindow"))(d, w);
}
int XMapRaised(Display *d, Window w) { return XMapWindow(d, w); }
int XSetInputFocus(Display *d, Window w, int revert, Time time) {
    (void)d;
    (void)w;
    (void)revert;
    (void)time;
    return 1;
}
Status XSendEvent(Display *d, Window w, Bool propagate, long mask, XEvent *event) {
    if (event->type == ClientMessage &&
        event->xclient.message_type == XInternAtom(d, "_NET_ACTIVE_WINDOW", False))
        return 1;
    return ((Status (*)(Display *, Window, Bool, long, XEvent *))dlsym(RTLD_NEXT, "XSendEvent"))(
        d, w, propagate, mask, event);
}
static xcb_atom_t atom(xcb_connection_t *c, const char *name) {
    xcb_intern_atom_reply_t *r = xcb_intern_atom_reply(c, xcb_intern_atom(c, 0, strlen(name), name), NULL);
    xcb_atom_t a = r ? r->atom : 0;
    free(r);
    return a;
}
static void place_xcb(xcb_connection_t *c, xcb_window_t w) {
    xcb_get_window_attributes_reply_t *a =
        xcb_get_window_attributes_reply(c, xcb_get_window_attributes(c, w), NULL);
    if (!a)
        return;
    int override = a->override_redirect;
    free(a);
    if (override)
        return;
    xcb_query_tree_reply_t *tree = xcb_query_tree_reply(c, xcb_query_tree(c, w), NULL);
    if (!tree)
        return;
    int root_child = tree->parent == tree->root;
    free(tree);
    if (!root_child)
        return;
    uint32_t zero = 0;
    xcb_change_property(c, XCB_PROP_MODE_REPLACE, w, atom(c, "_NET_WM_USER_TIME"), XCB_ATOM_CARDINAL, 32, 1,
                        &zero);
    uint32_t wm[9] = {0};
    xcb_get_property_reply_t *wmr = xcb_get_property_reply(
        c, xcb_get_property(c, 0, w, XCB_ATOM_WM_HINTS, XCB_ATOM_WM_HINTS, 0, 9), NULL);
    if (wmr && wmr->format == 32) {
        int n = xcb_get_property_value_length(wmr);
        if (n > (int)sizeof(wm))
            n = sizeof(wm);
        memcpy(wm, xcb_get_property_value(wmr), n);
    }
    free(wmr);
    wm[0] |= InputHint;
    wm[1] = 0;
    xcb_change_property(c, XCB_PROP_MODE_REPLACE, w, XCB_ATOM_WM_HINTS, XCB_ATOM_WM_HINTS, 32, 9, wm);
    uint32_t hints[18] = {0};
    xcb_get_property_reply_t *r = xcb_get_property_reply(
        c, xcb_get_property(c, 0, w, XCB_ATOM_WM_NORMAL_HINTS, XCB_ATOM_WM_SIZE_HINTS, 0, 18), NULL);
    if (r && r->format == 32) {
        int bytes = xcb_get_property_value_length(r);
        if (bytes > (int)sizeof(hints))
            bytes = sizeof(hints);
        memcpy(hints, xcb_get_property_value(r), bytes);
    }
    free(r);
    hints[0] |= USPosition | PPosition;
    hints[1] = coordinate("FIDGETS_TEST_WINDOW_X");
    hints[2] = coordinate("FIDGETS_TEST_WINDOW_Y");
    xcb_change_property(c, XCB_PROP_MODE_REPLACE, w, XCB_ATOM_WM_NORMAL_HINTS, XCB_ATOM_WM_SIZE_HINTS, 32, 18,
                        hints);
    xcb_configure_window(c, w, XCB_CONFIG_WINDOW_X | XCB_CONFIG_WINDOW_Y, hints + 1);
}
xcb_void_cookie_t xcb_map_window(xcb_connection_t *c, xcb_window_t w) {
    place_xcb(c, w);
    return ((xcb_void_cookie_t (*)(xcb_connection_t *, xcb_window_t))dlsym(RTLD_NEXT, "xcb_map_window"))(c,
                                                                                                         w);
}
xcb_void_cookie_t xcb_map_window_checked(xcb_connection_t *c, xcb_window_t w) {
    place_xcb(c, w);
    return ((xcb_void_cookie_t (*)(xcb_connection_t *, xcb_window_t))dlsym(RTLD_NEXT,
                                                                           "xcb_map_window_checked"))(c, w);
}
xcb_void_cookie_t xcb_set_input_focus(xcb_connection_t *c, uint8_t revert, xcb_window_t w,
                                      xcb_timestamp_t time) {
    (void)revert;
    (void)w;
    (void)time;
    return xcb_no_operation(c);
}
xcb_void_cookie_t xcb_set_input_focus_checked(xcb_connection_t *c, uint8_t revert, xcb_window_t w,
                                              xcb_timestamp_t time) {
    (void)revert;
    (void)w;
    (void)time;
    return xcb_no_operation_checked(c);
}
xcb_void_cookie_t xcb_send_event(xcb_connection_t *c, uint8_t propagate, xcb_window_t w, uint32_t mask,
                                 const char *data) {
    const xcb_client_message_event_t *event = (const void *)data;
    if ((event->response_type & 127) == XCB_CLIENT_MESSAGE && event->type == atom(c, "_NET_ACTIVE_WINDOW"))
        return xcb_no_operation(c);
    return ((xcb_void_cookie_t (*)(xcb_connection_t *, uint8_t, xcb_window_t, uint32_t, const char *))dlsym(
        RTLD_NEXT, "xcb_send_event"))(c, propagate, w, mask, data);
}
xcb_void_cookie_t xcb_send_event_checked(xcb_connection_t *c, uint8_t propagate, xcb_window_t w,
                                         uint32_t mask, const char *data) {
    const xcb_client_message_event_t *event = (const void *)data;
    if ((event->response_type & 127) == XCB_CLIENT_MESSAGE && event->type == atom(c, "_NET_ACTIVE_WINDOW"))
        return xcb_no_operation_checked(c);
    return ((xcb_void_cookie_t (*)(xcb_connection_t *, uint8_t, xcb_window_t, uint32_t, const char *))dlsym(
        RTLD_NEXT, "xcb_send_event_checked"))(c, propagate, w, mask, data);
}

// Chromium serializes X11 requests itself instead of using xcb_map_window and
// xcb_set_input_focus. Cover that path as well as the generated XCB wrappers.
#include <xcb/xcbext.h>
static __thread int applying_policy;
unsigned int xcb_send_request(xcb_connection_t *c, int flags, struct iovec *vector,
                              const xcb_protocol_request_t *request) {
    unsigned int (*send)(xcb_connection_t *, int, struct iovec *, const xcb_protocol_request_t *) =
        dlsym(RTLD_NEXT, "xcb_send_request");
    if (applying_policy || request->ext || !request->count || !vector[0].iov_len)
        return send(c, flags, vector, request);
    unsigned char bytes[sizeof(xcb_send_event_request_t)] = {0};
    size_t copied = 0;
    for (size_t i = 0; i < request->count && copied < sizeof(bytes); ++i) {
        size_t count = vector[i].iov_len;
        if (count > sizeof(bytes) - copied)
            count = sizeof(bytes) - copied;
        if (vector[i].iov_base)
            memcpy(bytes + copied, vector[i].iov_base, count);
        copied += count;
    }
    unsigned opcode = flags & XCB_REQUEST_RAW ? bytes[0] : request->opcode;
    applying_policy = 1;
    int suppress = opcode == XCB_SET_INPUT_FOCUS;
    if (opcode == XCB_SEND_EVENT && copied >= sizeof(xcb_send_event_request_t)) {
        xcb_send_event_request_t message;
        memcpy(&message, bytes, sizeof(message));
        xcb_client_message_event_t event;
        memcpy(&event, message.event, sizeof(event));
        suppress =
            (event.response_type & 127) == XCB_CLIENT_MESSAGE && event.type == atom(c, "_NET_ACTIVE_WINDOW");
    }
    if (opcode == XCB_MAP_WINDOW && copied >= sizeof(xcb_map_window_request_t)) {
        xcb_map_window_request_t map;
        memcpy(&map, bytes, sizeof(map));
        place_xcb(c, map.window);
    }
    if (suppress) {
        unsigned int sequence =
            (flags & XCB_REQUEST_CHECKED ? xcb_no_operation_checked(c) : xcb_no_operation(c)).sequence;
        applying_policy = 0;
        return sequence;
    }
    applying_policy = 0;
    return send(c, flags, vector, request);
}
