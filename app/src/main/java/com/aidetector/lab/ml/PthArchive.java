package com.aidetector.lab.ml;

import java.io.Closeable;
import java.io.EOFException;
import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Reads a PyTorch {@code .pth} checkpoint (new zipfile serialization) directly, without
 * any conversion step: the archive is indexed, the embedded pickle is interpreted, and
 * every tensor is resolved to an absolute byte range inside the ZIP so weights can be
 * streamed on demand.
 *
 * <p>This is what lets the app run the <em>official</em> checkpoints published by the
 * model authors, byte for byte, instead of a re-exported format.
 */
public final class PthArchive implements Closeable {

    public static final int DT_F32 = 1;
    public static final int DT_F16 = 2;
    public static final int DT_I64 = 3;
    public static final int DT_I32 = 4;
    public static final int DT_U8 = 5;

    /** A tensor entry: which storage it lives in, its offset and its logical shape. */
    public static final class TensorRef {
        public final String name;
        public final String storageKey;
        public final long storageOffset;
        public final long[] shape;
        public final int dtype;

        TensorRef(String name, String storageKey, long storageOffset, long[] shape, int dtype) {
            this.name = name;
            this.storageKey = storageKey;
            this.storageOffset = storageOffset;
            this.shape = shape;
            this.dtype = dtype;
        }

        public long numel() {
            long n = 1;
            for (long d : shape) n *= d;
            return n;
        }

        @Override public String toString() {
            StringBuilder sb = new StringBuilder(name).append(' ');
            sb.append('[');
            for (int i = 0; i < shape.length; i++) {
                if (i > 0) sb.append(',');
                sb.append(shape[i]);
            }
            return sb.append(']').toString();
        }
    }

    private static final class Entry {
        String name;
        int method;
        long compressedSize;
        long size;
        long localHeaderOffset;
        long dataOffset = -1;   // resolved lazily once, then reused
    }

    private final File file;
    private final RandomAccessFile raf;
    private final FileChannel channel;
    private final String prefix;
    private final Map<String, Entry> entries = new HashMap<>();
    private final Map<String, TensorRef> tensors = new LinkedHashMap<>();

    public PthArchive(File f) throws IOException {
        this.file = f;
        this.raf = new RandomAccessFile(f, "r");
        this.channel = raf.getChannel();
        readCentralDirectory();
        String pklName = null;
        for (String n : entries.keySet()) {
            if (n.endsWith("data.pkl")) { pklName = n; break; }
        }
        if (pklName == null) throw new IOException("data.pkl not found in " + f.getName());
        this.prefix = pklName.substring(0, pklName.length() - "data.pkl".length());
        parsePickle(readEntry(pklName));
    }

    public int tensorCount() { return tensors.size(); }
    public Map<String, TensorRef> tensors() { return tensors; }

    public TensorRef tensor(String name) {
        TensorRef t = tensors.get(name);
        if (t == null) throw new IllegalArgumentException("tensor not found: " + name);
        return t;
    }

    public boolean has(String name) { return tensors.containsKey(name); }

    // ---------------------------------------------------------------- ZIP index

    private void readCentralDirectory() throws IOException {
        long size = channel.size();
        int tail = (int) Math.min(size, 66_000);
        ByteBuffer buf = ByteBuffer.allocate(tail).order(ByteOrder.LITTLE_ENDIAN);
        channel.read(buf, size - tail);
        buf.flip();
        int eocd = -1;
        for (int i = tail - 22; i >= 0; i--) {
            if (buf.getInt(i) == 0x06054b50) { eocd = i; break; }
        }
        if (eocd < 0) throw new IOException("not a zip archive (no EOCD)");
        long cdSize = buf.getInt(eocd + 12) & 0xffffffffL;
        long cdOffset = buf.getInt(eocd + 16) & 0xffffffffL;
        long total = buf.getShort(eocd + 10) & 0xffff;

        if (cdOffset == 0xffffffffL || total == 0xffffL) {
            // ZIP64: locator sits right before the classic EOCD record.
            long locOff = size - tail + eocd - 20;
            ByteBuffer loc = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN);
            channel.read(loc, locOff);
            loc.flip();
            if (loc.getInt(0) == 0x07064b50) {
                long z64 = loc.getLong(8);
                ByteBuffer z = ByteBuffer.allocate(56).order(ByteOrder.LITTLE_ENDIAN);
                channel.read(z, z64);
                z.flip();
                if (z.getInt(0) == 0x06064b50) {
                    total = z.getLong(32);
                    cdSize = z.getLong(40);
                    cdOffset = z.getLong(48);
                }
            }
        }

        ByteBuffer cd = ByteBuffer.allocate((int) cdSize).order(ByteOrder.LITTLE_ENDIAN);
        channel.read(cd, cdOffset);
        cd.flip();
        int p = 0;
        for (long i = 0; i < total; i++) {
            if (cd.getInt(p) != 0x02014b50) throw new IOException("bad central directory at " + p);
            Entry e = new Entry();
            e.method = cd.getShort(p + 10) & 0xffff;
            e.compressedSize = cd.getInt(p + 20) & 0xffffffffL;
            e.size = cd.getInt(p + 24) & 0xffffffffL;
            int nameLen = cd.getShort(p + 28) & 0xffff;
            int extraLen = cd.getShort(p + 30) & 0xffff;
            int commentLen = cd.getShort(p + 32) & 0xffff;
            e.localHeaderOffset = cd.getInt(p + 42) & 0xffffffffL;
            byte[] nb = new byte[nameLen];
            cd.position(p + 46);
            cd.get(nb);
            e.name = new String(nb, StandardCharsets.UTF_8);

            if (extraLen > 0) {
                int ep = p + 46 + nameLen;
                int end = ep + extraLen;
                while (ep + 4 <= end) {
                    int tag = cd.getShort(ep) & 0xffff;
                    int len = cd.getShort(ep + 2) & 0xffff;
                    if (tag == 0x0001) {
                        int q = ep + 4;
                        if (e.size == 0xffffffffL) { e.size = cd.getLong(q); q += 8; }
                        if (e.compressedSize == 0xffffffffL) { e.compressedSize = cd.getLong(q); q += 8; }
                        if (e.localHeaderOffset == 0xffffffffL) { e.localHeaderOffset = cd.getLong(q); }
                    }
                    ep += 4 + len;
                }
            }
            entries.put(e.name, e);
            p += 46 + nameLen + extraLen + commentLen;
        }
    }

    /** Absolute file offset of the first payload byte of an entry (cached on the entry). */
    private long dataOffset(Entry e) throws IOException {
        if (e.dataOffset >= 0) {
            return e.dataOffset;
        }
        ByteBuffer h = ByteBuffer.allocate(30).order(ByteOrder.LITTLE_ENDIAN);
        channel.read(h, e.localHeaderOffset);
        h.flip();
        if (h.getInt(0) != 0x04034b50) throw new IOException("bad local header for " + e.name);
        int nameLen = h.getShort(26) & 0xffff;
        int extraLen = h.getShort(28) & 0xffff;
        e.dataOffset = e.localHeaderOffset + 30 + nameLen + extraLen;
        return e.dataOffset;
    }

    private byte[] readEntry(String name) throws IOException {
        Entry e = entries.get(name);
        if (e == null) throw new IOException("missing entry " + name);
        long off = dataOffset(e);
        // For deflated entries the on-disk payload is compressedSize bytes; allocating
        // e.size here would read past the entry into the next one.
        long rawLen = e.method == 8 ? e.compressedSize : e.size;
        byte[] raw = new byte[(int) rawLen];
        ByteBuffer bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        while (bb.hasRemaining()) {
            int n = channel.read(bb, off + bb.position());
            if (n < 0) throw new EOFException("truncated entry " + name);
        }
        if (e.method == 8) {
            java.util.zip.Inflater inf = new java.util.zip.Inflater();
            inf.setInput(raw);
            byte[] out = new byte[(int) e.size];
            try {
                int n = inf.inflate(out);
                if (n != out.length) throw new IOException("inflate short read: " + n + " / " + out.length);
                return out;
            } catch (java.util.zip.DataFormatException ex) {
                throw new IOException("inflate failed: " + ex.getMessage());
            } finally {
                inf.end();
            }
        }
        return raw;
    }

    // ------------------------------------------------------------ tensor access

    /**
     * Streams a float32 tensor straight into native memory. No heap copy of the weights
     * is ever created, which keeps peak memory bounded on device.
     */
    public void readInto(String tensorName, org.bytedeco.javacpp.FloatPointer dst) throws IOException {
        TensorRef t = tensor(tensorName);
        if (t.dtype != DT_F32) throw new IOException("tensor " + tensorName + " is not float32");
        Entry e = entries.get(prefix + "data/" + t.storageKey);
        if (e == null) throw new IOException("missing storage " + t.storageKey + " for " + tensorName);
        if (e.method != 0) throw new IOException("storage " + t.storageKey + " is compressed; unsupported");
        long off = dataOffset(e) + t.storageOffset * 4L;
        long bytes = t.numel() * 4L;
        ByteBuffer bb = dst.asByteBuffer();
        bb.order(ByteOrder.LITTLE_ENDIAN);
        bb.position(0);
        bb.limit((int) bytes);
        long done = 0;
        while (done < bytes) {
            int n = channel.read(bb, off + done);
            if (n < 0) throw new EOFException("truncated storage for " + tensorName);
            done += n;
        }
    }

    /** Convenience for small tensors (norms, biases, scalars). */
    public float[] readFloats(String tensorName) throws IOException {
        TensorRef t = tensor(tensorName);
        float[] out = new float[(int) t.numel()];
        try (org.bytedeco.javacpp.PointerScope scope = new org.bytedeco.javacpp.PointerScope()) {
            org.bytedeco.javacpp.FloatPointer p = new org.bytedeco.javacpp.FloatPointer(out.length);
            scope.attach(p);
            readInto(tensorName, p);
            p.get(out);
        }
        return out;
    }

    @Override public void close() throws IOException {
        channel.close();
        raf.close();
    }

    public File file() { return file; }

    // ------------------------------------------------------------------ pickle

    private void parsePickle(byte[] data) throws IOException {
        PickleVM vm = new PickleVM(data);
        Object root = vm.run();
        if (!(root instanceof Map)) throw new IOException("unexpected pickle root: " + (root == null ? "null" : root.getClass()));
        @SuppressWarnings("unchecked")
        Map<Object, Object> map = (Map<Object, Object>) root;
        // checkpoints are either a bare state_dict or {"model_state_dict": ...}
        Object sd = map;
        for (Object k : map.keySet()) {
            String ks = String.valueOf(k);
            if (ks.equals("model_state_dict") || ks.equals("state_dict") || ks.equals("model")) {
                Object v = map.get(k);
                if (v instanceof Map) { sd = v; break; }
            }
        }
        @SuppressWarnings("unchecked")
        Map<Object, Object> sm = (Map<Object, Object>) sd;
        for (Map.Entry<Object, Object> en : sm.entrySet()) {
            if (en.getValue() instanceof TensorRef) {
                TensorRef t = (TensorRef) en.getValue();
                tensors.put(String.valueOf(en.getKey()),
                        new TensorRef(String.valueOf(en.getKey()), t.storageKey, t.storageOffset, t.shape, t.dtype));
            }
        }
        if (tensors.isEmpty()) throw new IOException("no tensors decoded from checkpoint");
    }

    /** Minimal but sufficient pickle interpreter for torch checkpoints. */
    private static final class PickleVM {
        private final byte[] b;
        private int p;
        private final List<Object> stack = new ArrayList<>();
        private final List<Integer> marks = new ArrayList<>();
        private final Map<Integer, Object> memo = new HashMap<>();

        PickleVM(byte[] data) { this.b = data; }

        private static final class Global {
            final String module, name;
            Global(String m, String n) { module = m; name = n; }
            public String toString() { return module + "." + name; }
        }

        private static final class StorageRef {
            final String key;
            final int dtype;
            long numel;
            StorageRef(String key, int dtype) { this.key = key; this.dtype = dtype; }
        }

        Object run() throws IOException {
            while (p < b.length) {
                int op = b[p++] & 0xff;
                switch (op) {
                    case 0x80: p++; break;                    // PROTO
                    case 0x95: p += 8; break;                 // FRAME
                    case '.': return pop();                   // STOP
                    case '(': marks.add(stack.size()); break; // MARK
                    case '0': stack.remove(stack.size() - 1); break;
                    case '1': popToMark(); break;
                    case '2': stack.add(stack.get(stack.size() - 1)); break;
                    case 'N': stack.add(null); break;
                    case 0x88: stack.add(Boolean.TRUE); break;
                    case 0x89: stack.add(Boolean.FALSE); break;
                    case 'J': stack.add((long) readIntLE(4)); break;
                    case 'K': stack.add((long) (b[p++] & 0xff)); break;
                    case 'M': stack.add((long) readU16LE()); break;
                    case 'I': stack.add(parseLongAscii()); break;
                    case 'L': stack.add(parseLongAscii()); break;
                    case 0x8a: { int n = b[p++] & 0xff; stack.add(readVarLong(n)); break; }
                    case 'F': stack.add(Double.parseDouble(readLine())); break;
                    case 'G': { byte[] x = new byte[8]; System.arraycopy(b, p, x, 0, 8); p += 8;
                                long v = 0; for (int i = 7; i >= 0; i--) v = (v << 8) | (x[i] & 0xff);
                                stack.add(Double.longBitsToDouble(v)); break; }
                    case 'X': { int n = readIntLE(4); stack.add(new String(b, p, n, StandardCharsets.UTF_8)); p += n; break; }
                    case 0x8c: { int n = b[p++] & 0xff; stack.add(new String(b, p, n, StandardCharsets.UTF_8)); p += n; break; }
                    case 'V': stack.add(readLine()); break;
                    case 'T': { int n = readIntLE(4); stack.add(new String(b, p, n, StandardCharsets.ISO_8859_1)); p += n; break; }
                    case 'U': { int n = b[p++] & 0xff; stack.add(new String(b, p, n, StandardCharsets.ISO_8859_1)); p += n; break; }
                    case 'B': { int n = readIntLE(4); byte[] x = new byte[n]; System.arraycopy(b, p, x, 0, n); p += n; stack.add(x); break; }
                    case 'C': { int n = b[p++] & 0xff; byte[] x = new byte[n]; System.arraycopy(b, p, x, 0, n); p += n; stack.add(x); break; }
                    case ']': stack.add(new ArrayList<>()); break;
                    case 'l': stack.add(popToMark()); break;
                    case 'a': { Object v = pop(); @SuppressWarnings("unchecked") List<Object> l = (List<Object>) peek(); l.add(v); break; }
                    case 'e': {
                        List<Object> items = popToMark();
                        @SuppressWarnings("unchecked") List<Object> l = (List<Object>) peek();
                        l.addAll(items);
                        break;
                    }
                    case ')': stack.add(new ArrayList<>()); break;
                    case 't': stack.add(popToMark()); break;
                    case 0x85: { Object a = pop(); List<Object> l = new ArrayList<>(1); l.add(a); stack.add(l); break; }
                    case 0x86: { Object a = pop(), c = pop(); List<Object> l = new ArrayList<>(2); l.add(c); l.add(a); stack.add(l); break; }
                    case 0x87: { Object a = pop(), c = pop(), d = pop();
                                 List<Object> l = new ArrayList<>(3); l.add(d); l.add(c); l.add(a); stack.add(l); break; }
                    case '}': stack.add(new LinkedHashMap<Object, Object>()); break;
                    case 'd': { List<Object> kv = popToMark();
                                @SuppressWarnings("unchecked") Map<Object, Object> m = (Map<Object, Object>) peek();
                                for (int i = 0; i + 1 < kv.size(); i += 2) m.put(kv.get(i), kv.get(i + 1));
                                break; }
                    case 's': { Object v = pop(), k = pop();
                                @SuppressWarnings("unchecked") Map<Object, Object> m = (Map<Object, Object>) peek();
                                m.put(k, v); break; }
                    case 'u': { List<Object> kv = popToMark();
                                @SuppressWarnings("unchecked") Map<Object, Object> m = (Map<Object, Object>) peek();
                                for (int i = 0; i + 1 < kv.size(); i += 2) m.put(kv.get(i), kv.get(i + 1));
                                break; }
                    case 'c': {
                        String module = readLine();
                        String name = readLine();
                        stack.add(new Global(module, name));
                        break;
                    }
                    case 0x93: { Object name = pop(), module = pop();
                                 stack.add(new Global(String.valueOf(module), String.valueOf(name))); break; }
                    case 'R': {
                        Object args = pop();
                        Object func = pop();
                        stack.add(reduce(func, args));
                        break;
                    }
                    case 0x81: {   // NEWOBJ
                        Object args = pop();
                        Object cls = pop();
                        stack.add(newObject(cls, args));
                        break;
                    }
                    case 0x92: {   // NEWOBJ_EX
                        Object kwargs = pop();
                        Object args = pop();
                        Object cls = pop();
                        stack.add(newObject(cls, args));
                        break;
                    }
                    case 'b': {
                        Object state = pop();
                        Object obj = pop();
                        if (obj instanceof Map && state instanceof Map) {
                            @SuppressWarnings("unchecked") Map<Object, Object> a = (Map<Object, Object>) obj;
                            @SuppressWarnings("unchecked") Map<Object, Object> s2 = (Map<Object, Object>) state;
                            a.putAll(s2);
                        }
                        stack.add(obj);
                        break;
                    }
                    case 'q': { int i = b[p++] & 0xff; memo.put(i, peek()); break; }
                    case 'r': { int i = readIntLE(4); memo.put(i, peek()); break; }
                    case 0x94: memo.put(memo.size(), peek()); break;
                    case 'h': { int i = b[p++] & 0xff; stack.add(memo.get(i)); break; }
                    case 'j': { int i = readIntLE(4); stack.add(memo.get(i)); break; }
                    case 'Q': {
                        Object pid = pop();
                        stack.add(persistent(pid));
                        break;
                    }
                    case 'p': readLine(); break;   // PUT (rare)
                    case 'g': readLine(); break;   // GET (rare)
                    default:
                        throw new IOException("unsupported pickle opcode 0x" + Integer.toHexString(op) + " at " + (p - 1));
                }
            }
            throw new IOException("pickle stream ended without STOP");
        }

        private Object newObject(Object cls, Object args) {
            String n = String.valueOf(cls);
            // Only plain attribute bags show up in these checkpoints (e.g. argparse.Namespace).
            if (n.endsWith("Namespace") || n.endsWith("dict") || n.endsWith("OrderedDict")) {
                return new LinkedHashMap<Object, Object>();
            }
            return new LinkedHashMap<Object, Object>();
        }

        private Object persistent(Object pid) throws IOException {
            if (!(pid instanceof List)) return null;
            List<?> t = (List<?>) pid;
            if (t.size() < 3 || !"storage".equals(String.valueOf(t.get(0)))) return null;
            Object type = t.get(1);
            String key = String.valueOf(t.get(2));
            int dtype = DT_F32;
            String tn = String.valueOf(type);
            if (tn.endsWith("HalfStorage")) dtype = DT_F16;
            else if (tn.endsWith("DoubleStorage")) dtype = DT_F32;
            else if (tn.endsWith("LongStorage")) dtype = DT_I64;
            else if (tn.endsWith("IntStorage")) dtype = DT_I32;
            else if (tn.endsWith("ByteStorage") || tn.endsWith("BoolStorage")) dtype = DT_U8;
            StorageRef r = new StorageRef(key, dtype);
            if (t.size() >= 5 && t.get(4) instanceof Long) r.numel = (Long) t.get(4);
            return r;
        }

        private Object reduce(Object func, Object args) throws IOException {
            List<?> a = args instanceof List ? (List<?>) args : new ArrayList<>();
            String fn = String.valueOf(func);
            if (fn.endsWith("_rebuild_tensor_v2") || fn.endsWith("_rebuild_tensor")
                    || fn.endsWith("_rebuild_parameter") || fn.endsWith("_rebuild_parameter_with_state")) {
                if (a.isEmpty() || !(a.get(0) instanceof StorageRef)) return null;
                StorageRef st = (StorageRef) a.get(0);
                long offset = a.size() > 1 && a.get(1) instanceof Long ? (Long) a.get(1) : 0L;
                long[] shape = toLongs(a.size() > 2 ? a.get(2) : null);
                int dtype = st.dtype;
                return new TensorRef(null, st.key, offset, shape, dtype);
            }
            if (fn.endsWith("OrderedDict") || fn.endsWith("dict")) {
                return new LinkedHashMap<Object, Object>();
            }
            if (fn.endsWith("_rebuild_from_type_v2")) {
                return a.size() > 2 ? a.get(2) : null;
            }
            return null;
        }

        private static long[] toLongs(Object o) {
            if (!(o instanceof List)) return new long[0];
            List<?> l = (List<?>) o;
            long[] r = new long[l.size()];
            for (int i = 0; i < r.length; i++) {
                Object v = l.get(i);
                r[i] = v instanceof Long ? (Long) v : v instanceof Number ? ((Number) v).longValue() : 0L;
            }
            return r;
        }

        private Object peek() { return stack.get(stack.size() - 1); }

        private Object pop() { return stack.remove(stack.size() - 1); }

        private List<Object> popToMark() {
            int m = marks.remove(marks.size() - 1);
            List<Object> items = new ArrayList<>(stack.subList(m, stack.size()));
            while (stack.size() > m) stack.remove(stack.size() - 1);
            return items;
        }

        private int readIntLE(int n) {
            int v = 0;
            for (int i = 0; i < n; i++) v |= (b[p + i] & 0xff) << (8 * i);
            p += n;
            return v;
        }

        private int readU16LE() {
            int v = (b[p] & 0xff) | ((b[p + 1] & 0xff) << 8);
            p += 2;
            return v;
        }

        private long readVarLong(int n) {
            long v = 0;
            for (int i = 0; i < n; i++) v |= ((long) (b[p + i] & 0xff)) << (8 * i);
            p += n;
            if (n > 0 && n < 8 && (b[p - 1] & 0x80) != 0) v |= (-1L) << (8 * n);
            return v;
        }

        private String readLine() {
            int s = p;
            while (p < b.length && b[p] != '\n') p++;
            String s2 = new String(b, s, p - s, StandardCharsets.ISO_8859_1);
            p++;
            return s2;
        }

        private long parseLongAscii() {
            String s = readLine();
            try {
                return Long.parseLong(s.trim());
            } catch (NumberFormatException e) {
                return 0L;
            }
        }
    }
}
