#!/usr/bin/env python3
"""The S7's changes to Scion's AIR frontend (MIT, tools/mesa/air at a6f4bc38), after ios-b1lte's apply.py.

  air-herolte.py MESA/src/compiler/air

What iOS 18's shaders (the iPhone XR's 22H352, 20335 modules in 196 .metallib files) need that iOS 16.5's and 26's did
not, found on a host build against that corpus (docs/herolte-metal.md). Each change checks the exact text it replaces
and fails loudly if the file moved; run twice, it says so and changes nothing.
"""
import sys

AIR = sys.argv[1]
done = []


def change(name, path, old, new, marker=None):
    p = f'{AIR}/{path}'
    s = open(p).read()
    if new in s or (marker and marker in s):
        done.append(f'{name} (already)')
        return
    if s.count(old) != 1:
        sys.exit(f'air-herolte: {name}: {path} is not as expected ({s.count(old)} matches)')
    open(p, 'w').write(s.replace(old, new))
    done.append(name)


# 1. iOS 18's sincos: air.fast_sincos.f32(float x, ptr c) returns sin(x) and writes cos(x) through c (the out-pointer
# form of Metal's sincos(x, thread T &cosval)). MercuryPoster's fluidity and pro24Main shaders use it, and the frontend
# took the pointer for a number ("a pointer where a number belongs", 87 modules of the corpus).
change('sincos through a pointer', 'air_intrinsics.c',
       '''   nir_def *a[4] = { 0 };
   for (unsigned i = 0; i < argc && i < 4; i++)
      if (!(a[i] = air_get_ssa(c, in->operands[1 + i])))
         return false;
''',
       '''   /* HEROLTE: air.[fast_]sincos(x, ptr) -- sin(x) returned, cos(x) written through the pointer (iOS 18) */
   if ((!strcmp(op, "fast_sincos") || !strcmp(op, "sincos")) && argc == 2) {
      nir_def *x = air_get_ssa(c, in->operands[1]);
      struct air_val *cp = air_get(c, in->operands[2]);
      if (!x || !cp)
         return false;
      if (cp->kind != AIR_VAL_PTR)
         return air_error(c, "intrinsic: air.%s writes its cosine through a pointer that is not "
                             "one place", op);
      bool exact = c->b.exact;
      c->b.exact = false;
      nir_def *s = nir_fsin(&c->b, x), *co = nir_fcos(&c->b, x);
      c->b.exact = exact;
      if (!air_store_ptr(c, cp->ptr, co, x->bit_size / 8))
         return false;
      air_set(c, &in->base, air_val_ssa(c, s));
      *handled = true;
      return true;
   }

   nir_def *a[4] = { 0 };
   for (unsigned i = 0; i < argc && i < 4; i++)
      if (!(a[i] = air_get_ssa(c, in->operands[1 + i])))
         return false;
''')

# 2. Aggregates through calls of the module's own functions, flattened: every number in a struct or array (nested ones
# too) is one NIR parameter, and the struct or array is rebuilt on the other side. Scion's frontend gave a returned
# struct one out-parameter per NUMBER member and dropped the others, and passed no aggregate argument at all.
# MercuryPoster's tori::*::torusVertex returns a metal::float3x3 -- { [3 x <3 x float>] } -- from
# rotationMatrixFromEuler and passes its array to pointMapped: "an array where a number belongs" (68 modules).
# param_glsl_type also gets the 8-bit width, which a flattened member can have (a boolean stays a 32-bit word, as\n# Scion has it: vsEdge of RoomPlan returns i1 members into int outputs).
change('8-bit parameters', 'air_to_nir.c',
       '''   return glsl_vector_type(bits == 16 ? GLSL_TYPE_FLOAT16 :
                           bits == 64 ? GLSL_TYPE_UINT64 : GLSL_TYPE_UINT,''',
       '''   return glsl_vector_type(bits == 16 ? GLSL_TYPE_FLOAT16 :
                           bits == 64 ? GLSL_TYPE_UINT64 :
                           bits == 8 ? GLSL_TYPE_UINT8 : bits == 1 ? GLSL_TYPE_BOOL : GLSL_TYPE_UINT,''')

change('aggregate leaves', 'air_to_nir.c',
       '''static struct air_val *air_constant_val(struct air_ctx *c, const struct air_constant *k);
''',
       '''/* HEROLTE: a struct or array crossing a call of the module's own functions, as its NUMBERS in order ("leaves"):
 * one NIR parameter each, rebuilt as an AIR_VAL_AGG on the other side. A pointer inside one has no leaf (such an
 * argument specialises the callee instead, translate_callee). */
static bool
agg_type(const struct air_type *t)
{
   return t->kind == AIR_TYPE_STRUCT || t->kind == AIR_TYPE_ARRAY;
}

static unsigned
agg_count(const struct air_type *t)
{
   return t->kind == AIR_TYPE_STRUCT ? t->num_members : (unsigned)t->count;
}

static const struct air_type *
agg_member(const struct air_type *t, unsigned k)
{
   return t->kind == AIR_TYPE_STRUCT ? t->members[k] : t->elem;
}

static unsigned
agg_leaves(const struct air_type *t)
{
   if (agg_type(t)) {
      unsigned n = 0;
      for (unsigned k = 0; k < agg_count(t); k++)
         n += agg_leaves(agg_member(t, k));
      return n;
   }
   return ret_member_is_number(t) ? 1 : 0;
}

static void
agg_leaf_types(const struct air_type *t, const struct air_type **out, unsigned *n)
{
   if (agg_type(t)) {
      for (unsigned k = 0; k < agg_count(t); k++)
         agg_leaf_types(agg_member(t, k), out, n);
   } else if (ret_member_is_number(t)) {
      out[(*n)++] = t;
   }
}

/* a value's leaves, in agg_leaf_types order; NULL for one it does not have (an undef member) */
static bool
agg_leaf_vals(struct air_ctx *c, const struct air_type *t, struct air_val *v, struct air_val **out,
              unsigned *n)
{
   if (agg_type(t)) {
      if (v && v->kind != AIR_VAL_AGG)
         return air_error(c, "instruction: a struct or array crossing a call that is not one here");
      for (unsigned k = 0; k < agg_count(t); k++)
         if (!agg_leaf_vals(c, agg_member(t, k), v && k < v->num_elems ? v->elems[k] : NULL, out, n))
            return false;
      return true;
   }
   if (!ret_member_is_number(t))
      return true;
   if (v && v->kind != AIR_VAL_SSA)
      return air_error(c, "instruction: a member of a struct or array crossing a call that is not "
                          "a number");
   out[(*n)++] = v;
   return true;
}

static struct air_val *
agg_from_leaves(struct air_ctx *c, const struct air_type *t, struct air_val **leaves, unsigned *n)
{
   if (agg_type(t)) {
      struct air_val *a = air_val_agg(c, agg_count(t));
      for (unsigned k = 0; k < agg_count(t); k++)
         a->elems[k] = agg_from_leaves(c, agg_member(t, k), leaves, n);
      return a;
   }
   if (!ret_member_is_number(t))
      return NULL;
   return leaves[(*n)++];
}

static struct air_val *air_constant_val(struct air_ctx *c, const struct air_constant *k);
''', marker='agg_leaf_types(const struct air_type *t, const struct air_type **out')

change('flattened struct return: emit', 'air_to_nir.c',
       '''      if (v->kind != AIR_VAL_AGG || v->num_elems != c->num_ret_fields)
         return air_error(c, "instruction: a returned struct that was never built, "
                             "from a function called in the module");
      for (unsigned i = 0; i < v->num_elems; i++) {
         if (!c->ret_fields[i] || !v->elems[i])
            continue;
         if (v->elems[i]->kind != AIR_VAL_SSA)
            return air_error(c, "instruction: field %u of a returned struct is not a "
                                "number, from a function called in the module", i);
         nir_def *d = v->elems[i]->def;
         nir_store_deref(&c->b, c->ret_fields[i], d,
                         nir_component_mask(d->num_components));
      }
      return true;''',
       '''      /* HEROLTE: one out-parameter per LEAF (agg_leaves), arrays and nested structs flattened */
      const struct air_type *rt = c->fn->fn_type->elem;
      if (v->kind != AIR_VAL_AGG)
         return air_error(c, "instruction: a returned struct that was never built, "
                             "from a function called in the module");
      unsigned nl = 0;
      struct air_val **leaves = rzalloc_array(c->mem_ctx, struct air_val *, MAX2(agg_leaves(rt), 1));
      if (!agg_leaf_vals(c, rt, v, leaves, &nl))
         return false;
      for (unsigned i = 0; i < nl && i < c->num_ret_fields; i++) {
         if (!c->ret_fields[i] || !leaves[i])
            continue;
         nir_def *d = leaves[i]->def;
         nir_store_deref(&c->b, c->ret_fields[i], d,
                         nir_component_mask(d->num_components));
      }
      return true;''')

change('flattened parameters: count', 'air_to_nir.c',
       '''   unsigned nret = 0;
   if (ret_struct) {
      for (unsigned i = 0; i < rt->num_members; i++)
         nret += ret_member_is_number(rt->members[i]);
   } else if (has_ret) {
      nret = 1;
   }
   unsigned nparams = 3 * f->num_args + nret + b2l_extra;   /* B2L (B1L-0084): a chosen pointer takes three */''',
       '''   unsigned nret = 0;
   if (ret_struct) {
      nret = agg_leaves(rt);   /* HEROLTE: every number in it */
   } else if (has_ret) {
      nret = 1;
   }
   unsigned nparams = 3 * f->num_args + nret + b2l_extra;   /* B2L (B1L-0084): a chosen pointer takes three */
   const struct air_type **ret_leaf =
      rzalloc_array(c->mem_ctx, const struct air_type *, MAX2(nret, 1));
   if (ret_struct) {
      unsigned nl = 0;
      agg_leaf_types(rt, ret_leaf, &nl);
   }''')

change('flattened parameters: return params', 'air_to_nir.c',
       '''   if (ret_struct) {
      for (unsigned i = 0; i < rt->num_members; i++) {
         if (!ret_member_is_number(rt->members[i]))
            continue;
         fn->params[idx++] = (nir_parameter){
            .num_components = 1, .bit_size = 32,
            .is_return = true,
            .mode = nir_var_function_temp,
            .type = param_glsl_type(c, rt->members[i]),
         };
      }
   } else if (has_ret) {''',
       '''   if (ret_struct) {
      for (unsigned i = 0; i < nret; i++) {
         fn->params[idx++] = (nir_parameter){
            .num_components = 1, .bit_size = 32,
            .is_return = true,
            .mode = nir_var_function_temp,
            .type = param_glsl_type(c, ret_leaf[i]),
         };
      }
   } else if (has_ret) {''')

change('flattened parameters: callee return fields', 'air_to_nir.c',
       '''      c->ret_fields = rzalloc_array(c->mem_ctx, nir_deref_instr *,
                                    MAX2(rt->num_members, 1));
      c->num_ret_fields = rt->num_members;
      unsigned p = 0;
      for (unsigned i = 0; i < rt->num_members; i++) {
         if (!ret_member_is_number(rt->members[i]))
            continue;
         c->ret_fields[i] =
            nir_build_deref_cast(&c->b, nir_load_param(&c->b, p++),
                                 nir_var_function_temp,
                                 param_glsl_type(c, rt->members[i]), 0);
      }''',
       '''      /* HEROLTE: one per leaf; at least one entry, so that emit_return knows it is in a struct-returning callee */
      c->ret_fields = rzalloc_array(c->mem_ctx, nir_deref_instr *, MAX2(nret, 1));
      c->num_ret_fields = MAX2(nret, 1);
      for (unsigned p = 0; p < nret; p++)
         c->ret_fields[p] =
            nir_build_deref_cast(&c->b, nir_load_param(&c->b, p),
                                 nir_var_function_temp,
                                 param_glsl_type(c, ret_leaf[p]), 0);''')

change('flattened parameters: call site return', 'air_to_nir.c',
       '''   nir_variable **fields = ret_struct ?
      rzalloc_array(c->mem_ctx, nir_variable *, MAX2(rt->num_members, 1)) : NULL;
   nir_call_instr *call = nir_call_instr_create(c->nir, fn);
   unsigned idx = 0;
   if (ret_struct) {
      for (unsigned i = 0; i < rt->num_members; i++) {
         if (!ret_member_is_number(rt->members[i]))
            continue;
         fields[i] = nir_local_variable_create(c->b.impl,
                                               param_glsl_type(c, rt->members[i]),
                                               "callret");
         call->params[idx++] =
            nir_src_for_ssa(&nir_build_deref_var(&c->b, fields[i])->def);
      }
   } else if (has_ret) {''',
       '''   /* HEROLTE: one local per leaf of a returned struct (agg_leaves) */
   unsigned nret_leaves = ret_struct ? agg_leaves(rt) : 0;
   const struct air_type **ret_leaf =
      rzalloc_array(c->mem_ctx, const struct air_type *, MAX2(nret_leaves, 1));
   nir_variable **fields = ret_struct ?
      rzalloc_array(c->mem_ctx, nir_variable *, MAX2(nret_leaves, 1)) : NULL;
   nir_call_instr *call = nir_call_instr_create(c->nir, fn);
   unsigned idx = 0;
   if (ret_struct) {
      unsigned nl = 0;
      agg_leaf_types(rt, ret_leaf, &nl);
      for (unsigned i = 0; i < nret_leaves; i++) {
         fields[i] = nir_local_variable_create(c->b.impl, param_glsl_type(c, ret_leaf[i]),
                                               "callret");
         call->params[idx++] =
            nir_src_for_ssa(&nir_build_deref_var(&c->b, fields[i])->def);
      }
   } else if (has_ret) {''')

change('flattened parameters: call site rebuild', 'air_to_nir.c',
       '''   if (ret_struct) {
      struct air_val *agg = air_val_agg(c, rt->num_members);
      for (unsigned i = 0; i < rt->num_members; i++)
         if (fields[i])
            agg->elems[i] = air_val_ssa(c, nir_load_var(&c->b, fields[i]));
      air_set(c, &in->base, agg);''',
       '''   if (ret_struct) {
      struct air_val **leaves = rzalloc_array(c->mem_ctx, struct air_val *, MAX2(nret_leaves, 1));
      for (unsigned i = 0; i < nret_leaves; i++)
         leaves[i] = air_val_ssa(c, nir_load_var(&c->b, fields[i]));
      unsigned n = 0;
      air_set(c, &in->base, agg_from_leaves(c, rt, leaves, &n));''')

# 3. A table of functions: a function's address is its number in the module plus one, stored and loaded as a 32-bit
# integer in the shader's own memory, and a call through it calls every function of the call's type whose address the
# module takes and keeps the one whose number it is (bcsel). Only for candidates that write no memory but their own:
# all of them run. MercuryPoster's shippou::*::compute keep materialTop/Center/Bottom/World in an `alloca [4 x ptr]`
# and computeColor calls one by index ("a function value used before it is defined").
change('function numbers', 'air_to_nir.c',
       '''   air_error(c, "instruction: a %s value used before it is defined%s%s",''',
       '''   /* HEROLTE: a function's address is its number in the module plus one (herolte_indirect_call) */
   if (v->kind == AIR_VALUE_FUNCTION) {
      for (unsigned i = 0; i < c->m->num_functions; i++) {
         if (&c->m->functions[i]->base != v)
            continue;
         nir_cursor use = c->b.cursor;
         c->b.cursor = c->const_cursor;
         struct air_val *val = air_val_ssa(c, nir_imm_int(&c->b, (int)i + 1));
         c->const_cursor = c->b.cursor;
         c->b.cursor = use;
         air_set(c, v, val);
         return val;
      }
   }
   air_error(c, "instruction: a %s value used before it is defined%s%s",''')

change('function numbers loaded back', 'air_to_nir.c',
       '''      nir_def *res = air_load_ptr(c, p->ptr, in->base.type, in->align);
      if (!res)
         return false;
      air_set(c, &in->base, air_val_ssa(c, res));
      return true;
   }
   case AIR_OP_STORE: {''',
       '''      /* HEROLTE: a pointer loaded from the shader's own memory is a function number stored there */
      if (in->base.type->kind == AIR_TYPE_POINTER && p->ptr.class == AIR_PTR_SCRATCH) {
         static const struct air_type herolte_i32 = { .kind = AIR_TYPE_INT, .bits = 32 };
         nir_def *fnum = air_load_ptr(c, p->ptr, &herolte_i32, in->align);
         if (!fnum)
            return false;
         air_set(c, &in->base, air_val_ssa(c, fnum));
         return true;
      }
      nir_def *res = air_load_ptr(c, p->ptr, in->base.type, in->align);
      if (!res)
         return false;
      air_set(c, &in->base, air_val_ssa(c, res));
      return true;
   }
   case AIR_OP_STORE: {''')

change('calls through a function number', 'air_to_nir.c',
       '''      if (callee->kind != AIR_VALUE_FUNCTION || !callee->name)
         return air_error(c, "instruction: a call through a pointer");''',
       '''      if (callee->kind != AIR_VALUE_FUNCTION || !callee->name)
         return herolte_indirect_call(c, in);   /* HEROLTE */''')

change('indirect call declaration', 'air_to_nir.c',
       '''static struct air_val *air_constant_val(struct air_ctx *c, const struct air_constant *k);
''',
       '''static struct air_val *air_constant_val(struct air_ctx *c, const struct air_constant *k);
static bool herolte_indirect_call(struct air_ctx *c, const struct air_inst *in);
''', marker='static bool herolte_indirect_call(struct air_ctx *c, const struct air_inst *in);')

INDIRECT = r'''
/* -- HEROLTE: calls through a function number (air_get: a function's address is its number plus one) -- */

/* whether a function writes nothing but its own memory: no stores through a pointer outside address space 0, no
 * atomics, no texture writes or barriers, and the same for the module functions it calls */
static bool
herolte_pure(const struct air_module *m, const struct air_function *f, unsigned depth)
{
   if (depth > 8)
      return false;
   for (unsigned b = 0; b < f->num_blocks; b++) {
      for (unsigned i = 0; i < f->blocks[b].num_insts; i++) {
         const struct air_inst *in = f->blocks[b].insts[i];
         if (in->op == AIR_OP_ATOMICRMW || in->op == AIR_OP_CMPXCHG)
            return false;
         if (in->op == AIR_OP_STORE) {
            const struct air_type *pt = in->operands[1]->type;
            if (!pt || pt->kind != AIR_TYPE_POINTER || pt->addrspace != 0)
               return false;
         }
         if (in->op == AIR_OP_CALL) {
            const struct air_value *ce = in->operands[0];
            if (ce->kind != AIR_VALUE_FUNCTION || !ce->name)
               return false;
            if (strstr(ce->name, "write") || strstr(ce->name, "atomic") || strstr(ce->name, "barrier") ||
                strstr(ce->name, "memcpy") || strstr(ce->name, "memset"))
               return false;
            for (unsigned k = 0; k < m->num_functions; k++)
               if (&m->functions[k]->base == ce && !m->functions[k]->is_declaration &&
                   !herolte_pure(m, m->functions[k], depth + 1))
                  return false;
         }
      }
   }
   return true;
}

/* whether the module uses a function's address anywhere but as the callee of a call */
static bool
herolte_address_taken(const struct air_module *m, const struct air_value *fv)
{
   for (unsigned g = 0; g < m->num_functions; g++) {
      const struct air_function *f = m->functions[g];
      for (unsigned b = 0; b < f->num_blocks; b++)
         for (unsigned i = 0; i < f->blocks[b].num_insts; i++) {
            const struct air_inst *in = f->blocks[b].insts[i];
            for (unsigned o = 0; o < in->num_operands; o++)
               if (in->operands[o] == fv && !(in->op == AIR_OP_CALL && o == 0))
                  return true;
         }
   }
   return false;
}

/* cond ? a : b, member by member; NULL when their shapes differ */
static struct air_val *
herolte_select(struct air_ctx *c, nir_def *cond, struct air_val *a, struct air_val *b)
{
   if (!a)
      return b;
   if (!b)
      return a;
   if (a->kind == AIR_VAL_SSA && b->kind == AIR_VAL_SSA && a->def->bit_size == b->def->bit_size &&
       a->def->num_components == b->def->num_components)
      return air_val_ssa(c, nir_bcsel(&c->b, cond, a->def, b->def));
   if (a->kind == AIR_VAL_AGG && b->kind == AIR_VAL_AGG && a->num_elems == b->num_elems) {
      struct air_val *r = air_val_agg(c, a->num_elems);
      for (unsigned k = 0; k < a->num_elems; k++) {
         r->elems[k] = herolte_select(c, cond, a->elems[k], b->elems[k]);
         if (a->elems[k] && b->elems[k] && !r->elems[k])
            return NULL;
      }
      return r;
   }
   return NULL;
}

static bool
herolte_indirect_call(struct air_ctx *c, const struct air_inst *in)
{
   nir_def *id = air_get_ssa(c, in->operands[0]);
   if (!id)
      return air_error(c, "instruction: a call through a pointer that is not a function's number");
   bool has_ret = in->base.type && in->base.type->kind != AIR_TYPE_VOID;
   struct air_val *acc = NULL;
   unsigned n = 0;
   for (unsigned i = 0; i < c->m->num_functions; i++) {
      const struct air_function *f = c->m->functions[i];
      if (f->is_declaration || !f->num_blocks || !f->base.name || f->fn_type != in->aux_type ||
          !herolte_address_taken(c->m, &f->base))
         continue;
      if (!herolte_pure(c->m, f, 0))
         return air_error(c, "instruction: a call through a pointer to %s, which writes memory, so "
                             "calling every candidate is not an option", f->base.name);
      if (!air_call_in_module(c, in, f->base.name))
         return false;
      n++;
      if (has_ret) {
         struct air_val *r = air_get(c, &in->base);
         if (!r)
            return false;
         acc = acc ? herolte_select(c, nir_ieq_imm(&c->b, id, (int)i + 1), r, acc) : r;
         if (!acc)
            return air_error(c, "instruction: a call through a pointer whose candidates return "
                                "values of different shapes");
      }
   }
   if (!n)
      return air_error(c, "instruction: a call through a pointer, and no function of its type "
                          "has its address taken");
   if (has_ret)
      air_set(c, &in->base, acc);
   return true;
}
'''
p = f'{AIR}/air_to_nir.c'
s = open(p).read()
if 'herolte_indirect_call(struct air_ctx *c, const struct air_inst *in)\n{' not in s:
    open(p, 'w').write(s.rstrip('\n') + '\n' + INDIRECT)
    done.append('indirect calls')
else:
    done.append('indirect calls (already)')

# 4. A phi of a struct or array: one register per leaf (agg_leaves), stored on every incoming edge and rebuilt as an
# aggregate where the phi stands. A struct holding a pointer stays refused (a pointer has no register here).
# MercuryPoster's shippou computeColor carries its ray-hit struct around a loop that way (236 modules of the corpus).
change('aggregate phis: context', 'air_private.h',
       '''   /* phi -> nir register decl */
   struct hash_table *phi_regs;''',
       '''   /* phi -> nir register decl */
   struct hash_table *phi_regs;
   /* HEROLTE: phi of a struct or array -> nir_def *[agg_leaves], one register per leaf (air_to_nir.c) */
   struct hash_table *herolte_agg_phis;''')

change('aggregate phis: registers', 'air_to_nir.c',
       '''         if (in->base.type->kind == AIR_TYPE_STRUCT ||
             in->base.type->kind == AIR_TYPE_ARRAY)
            return air_error(c, "instruction: a phi of %s, which NIR has no register for",''',
       '''         if (agg_type(in->base.type) && !herolte_agg_has_ptr(in->base.type)) {
            /* HEROLTE: one register per leaf */
            unsigned nl = agg_leaves(in->base.type), nt = 0;
            const struct air_type **lt =
               rzalloc_array(c->mem_ctx, const struct air_type *, MAX2(nl, 1));
            agg_leaf_types(in->base.type, lt, &nt);
            nir_def **regs = rzalloc_array(c->mem_ctx, nir_def *, MAX2(nl, 1));
            for (unsigned k = 0; k < nl; k++)
               regs[k] = nir_decl_reg(&entry, air_nir_components(lt[k]), air_nir_bit_size(c, lt[k]), 0);
            if (!c->herolte_agg_phis)
               c->herolte_agg_phis = _mesa_pointer_hash_table_create(c->mem_ctx);
            _mesa_hash_table_insert(c->herolte_agg_phis, in, regs);
            continue;
         }
         if (in->base.type->kind == AIR_TYPE_STRUCT ||
             in->base.type->kind == AIR_TYPE_ARRAY)
            return air_error(c, "instruction: a phi of %s, which NIR has no register for",''')

change('aggregate phis: has a pointer', 'air_to_nir.c',
       '''static struct air_val *air_constant_val(struct air_ctx *c, const struct air_constant *k);
static bool herolte_indirect_call(''',
       '''static bool
herolte_agg_has_ptr(const struct air_type *t)
{
   if (agg_type(t)) {
      for (unsigned k = 0; k < agg_count(t); k++)
         if (herolte_agg_has_ptr(agg_member(t, k)))
            return true;
      return false;
   }
   return t->kind == AIR_TYPE_POINTER;
}

static struct air_val *air_constant_val(struct air_ctx *c, const struct air_constant *k);
static bool herolte_indirect_call(''', marker='herolte_agg_has_ptr(const struct air_type *t)\n{')

change('aggregate phis: loads', 'air_to_nir.c',
       '''         struct hash_entry *e = _mesa_hash_table_search(c->phi_regs, in);
         air_set(c, &in->base,
                 air_val_ssa(c, nir_load_reg(&c->b, e->data)));''',
       '''         struct hash_entry *ae = c->herolte_agg_phis && agg_type(in->base.type) ?
            _mesa_hash_table_search(c->herolte_agg_phis, in) : NULL;
         if (ae) {   /* HEROLTE: the aggregate from its leaves' registers */
            nir_def **regs = ae->data;
            unsigned nl = agg_leaves(in->base.type), n = 0;
            struct air_val **leaves = rzalloc_array(c->mem_ctx, struct air_val *, MAX2(nl, 1));
            for (unsigned k = 0; k < nl; k++)
               leaves[k] = air_val_ssa(c, nir_load_reg(&c->b, regs[k]));
            air_set(c, &in->base, agg_from_leaves(c, in->base.type, leaves, &n));
            continue;
         }
         struct hash_entry *e = _mesa_hash_table_search(c->phi_regs, in);
         air_set(c, &in->base,
                 air_val_ssa(c, nir_load_reg(&c->b, e->data)));''')

change('aggregate phis: stores', 'air_to_nir.c',
       '''         struct hash_entry *re = _mesa_hash_table_search(c->phi_regs, in);
         if (!re)
            continue; /* a phi in an unreachable block, or one of pointers */''',
       '''         struct hash_entry *ae = c->herolte_agg_phis && agg_type(in->base.type) ?
            _mesa_hash_table_search(c->herolte_agg_phis, in) : NULL;
         if (ae) {   /* HEROLTE: each leaf into its register, on every edge */
            nir_def **regs = ae->data;
            unsigned nl = agg_leaves(in->base.type);
            for (unsigned k = 0; k < in->num_operands; k++) {
               struct hash_entry *ce = _mesa_hash_table_search(c->phi_cursors, in->targets[k]);
               if (!ce)
                  continue;
               c->b.cursor = *(nir_cursor *)ce->data;
               struct air_val *v = air_get(c, in->operands[k]);
               if (!v)
                  return false;
               struct air_val **leaves = rzalloc_array(c->mem_ctx, struct air_val *, MAX2(nl, 1));
               unsigned n = 0;
               if (!agg_leaf_vals(c, in->base.type, v, leaves, &n))
                  return false;
               for (unsigned q = 0; q < n; q++)
                  if (leaves[q])
                     nir_store_reg(&c->b, leaves[q]->def, regs[q]);
               *(nir_cursor *)ce->data = c->b.cursor;
            }
            continue;
         }
         struct hash_entry *re = _mesa_hash_table_search(c->phi_regs, in);
         if (!re)
            continue; /* a phi in an unreachable block, or one of pointers */''')

# 6. Varyings packed: 32-bit float varyings of fewer than four components share slots, in the order they appear (the
# order both stages take them in, add_varying), at a component offset (location_frac) and with the driver location
# of the first variable in the slot. Everything else keeps a slot of its own. One slot per varying ran past VAR31 into
# the per-patch slots: MercuryPoster's torusVertex has 40 to 55 varyings (36 to 51 of them scalars), 48 to 63
# components, which is 12 to 16 vec4 packed -- what the Mali-T880 has -- and 40 to 55 slots not.
change('packed varyings: helper', 'air_to_nir.c',
       '''/* fragment inputs and vertex outputs take the slots in the order they appear;''',
       '''/* HEROLTE: the slot and component of the next varying, first fit: a 32-bit float varying of fewer than four
 * components goes after the components of the first slot that has room for it and holds only such varyings; anything
 * else, and a varying that fits nowhere, takes the next empty slot. Read off the variables made so far, so both
 * stages, taking the same varyings in the same order, place them alike. (*next: Scion's counter, unused.) */
static bool
herolte_packable(const struct glsl_type *gt)
{
   return glsl_get_base_type(gt) == GLSL_TYPE_FLOAT && glsl_get_vector_elements(gt) < 4;
}

static unsigned
herolte_varying_slot(struct air_ctx *c, const struct air_type *t, nir_variable_mode mode, unsigned *next,
                     unsigned *frac)
{
   (void)next;
   unsigned comps = air_nir_components(t);
   bool packable = comps < 4 && air_type_is_float(air_type_scalar(t)) && air_nir_bit_size(c, t) == 32;
   uint8_t used[64] = { 0 };
   unsigned top = 0;
   nir_foreach_variable_with_modes(v, c->nir, mode) {
      if (v->data.location < VARYING_SLOT_VAR0 || v->data.location >= VARYING_SLOT_VAR0 + 64)
         continue;
      unsigned s = v->data.location - VARYING_SLOT_VAR0;
      unsigned end = herolte_packable(v->type) ? v->data.location_frac + glsl_get_vector_elements(v->type) : 4;
      used[s] = MAX2(used[s], end);
      top = MAX2(top, s + 1);
   }
   for (unsigned s = 0; packable && s < top; s++) {
      if (used[s] + comps <= 4) {
         *frac = used[s];
         return VARYING_SLOT_VAR0 + s;
      }
   }
   *frac = 0;
   return VARYING_SLOT_VAR0 + top;
}

/* the driver location of a varying: its slot's, when another variable is there already */
static unsigned
herolte_varying_driver_location(struct air_ctx *c, nir_variable_mode mode, unsigned slot, unsigned frac,
                                unsigned *count)
{
   if (frac) {
      nir_foreach_variable_with_modes(v, c->nir, mode)
         if (v->data.location == (int)slot)
            return v->data.driver_location;
   }
   return (*count)++;
}

/* fragment inputs and vertex outputs take the slots in the order they appear;''')

change('packed varyings: fragment inputs', 'air_to_nir.c',
       '''      unsigned slot = VARYING_SLOT_VAR0 + (*next_varying)++;
      const char *name = md_key_str(node, "air.arg_name");
      nir_variable *var = make_io_var(c, nir_var_shader_in, t, slot, name);
      var->data.driver_location = c->nir->num_inputs++;''',
       '''      unsigned frac = 0;   /* HEROLTE: packed (herolte_varying_slot) */
      unsigned slot = herolte_varying_slot(c, t, nir_var_shader_in, next_varying, &frac);
      const char *name = md_key_str(node, "air.arg_name");
      nir_variable *var = make_io_var(c, nir_var_shader_in, t, slot, name);
      var->data.location_frac = frac;
      var->data.driver_location =
         herolte_varying_driver_location(c, nir_var_shader_in, slot, frac, &c->nir->num_inputs);''')

change('packed varyings: vertex outputs', 'air_to_nir.c',
       '''      location = VARYING_SLOT_VAR0 + (*next_varying)++;
      add_varying(c, md_str(node, md_key(node, "air.vertex_output") + 1), location,
                  air_nir_components(t), node);''',
       '''      location = herolte_varying_slot(c, t, nir_var_shader_out, next_varying, &herolte_frac);   /* HEROLTE: packed */
      add_varying(c, md_str(node, md_key(node, "air.vertex_output") + 1), location,
                  air_nir_components(t), node);''')

change('packed varyings: output variable', 'air_to_nir.c',
       '''   nir_variable *var = make_io_var(c, nir_var_shader_out, t, location, name);
   var->data.index = index;
   var->data.driver_location = c->nir->num_outputs++;''',
       '''   nir_variable *var = make_io_var(c, nir_var_shader_out, t, location, name);
   var->data.index = index;
   var->data.location_frac = herolte_frac;   /* HEROLTE: packed varyings */
   var->data.driver_location = location >= VARYING_SLOT_VAR0 && location < VARYING_SLOT_PATCH0 ?
      herolte_varying_driver_location(c, nir_var_shader_out, location, herolte_frac, &c->nir->num_outputs) :
      c->nir->num_outputs++;''')

change('packed varyings: output component', 'air_to_nir.c',
       '''   unsigned location = ~0u, index = 0;
   const char *name = md_key_str(node, "air.arg_name");

   int rt = md_key(node, "air.render_target");''',
       '''   unsigned location = ~0u, index = 0, herolte_frac = 0;
   const char *name = md_key_str(node, "air.arg_name");

   int rt = md_key(node, "air.render_target");''')

# 7. A boolean member of an entry point's result, stored as the 32-bit integer its output is (make_io_var makes an i1
# output an int). With booleans one bit wide through calls (8-bit parameters, above), RoomPlan's vsEdge returned
# computeVertexOut's i1 members into int outputs and NIR refused the store.
change('boolean outputs as words', 'air_to_nir.c',
       '''         nir_store_var(&c->b, c->outputs[i].var, v->elems[i]->def,
                       BITFIELD_MASK(v->elems[i]->def->num_components));''',
       '''         nir_def *hd = v->elems[i]->def;   /* HEROLTE: a boolean into its 32-bit output */
         if (hd->bit_size == 1 && glsl_get_bit_size(glsl_without_array(c->outputs[i].var->type)) == 32)
            hd = nir_b2i32(&c->b, hd);
         nir_store_var(&c->b, c->outputs[i].var, hd,
                       BITFIELD_MASK(v->elems[i]->def->num_components));''')

change('boolean inputs from words', 'air_to_nir.c',
       '''      if (c->nir->info.stage == MESA_SHADER_FRAGMENT)
         add_varying(c, name, slot, air_nir_components(t), node);
      c->params[param] = air_val_ssa(c, nir_load_var(&c->b, var));''',
       '''      if (c->nir->info.stage == MESA_SHADER_FRAGMENT)
         add_varying(c, name, slot, air_nir_components(t), node);
      nir_def *hl = nir_load_var(&c->b, var);   /* HEROLTE: an i1 varying arrives as an int (RoomPlan's fsEdge) */
      if (air_nir_bit_size(c, t) == 1 && hl->bit_size != 1)
         hl = nir_ine_imm(&c->b, hl, 0);
      c->params[param] = air_val_ssa(c, hl);''')

# 5. air_metal_test only (not the library): --draw-attrib also configures attribute 2 with the texture coordinate.
# MercuryPoster's torusVertex reads position, normal and uv as attributes 0, 1 and 2; the harness configured 0, 1 and 3.
change('air_metal_test: attribute 2', 'air_metal_test.c',
       '''   shape->vertex_attribute[3] = (struct rwa_vertex_attribute){
      .format = l->uv.format, .offset = l->uv.offset, .buffer_index = l->uv.buffer };

   shape->vertex_layout[l->pos.buffer]''',
       '''   shape->vertex_attribute[3] = (struct rwa_vertex_attribute){
      .format = l->uv.format, .offset = l->uv.offset, .buffer_index = l->uv.buffer };
   shape->vertex_attribute[2] = shape->vertex_attribute[3];   /* HEROLTE: torusVertex's uv */

   shape->vertex_layout[l->pos.buffer]''')

# 8. A program-scope global's own initial value. plan_globals puts every global that is not a sampler, a function
# constant or threadgroup memory in scratch, "written by the static initializers" -- but a global with an initializer
# and no static initializer (`constant float2 quadVertices[6] = {...}`, addrspace 2) was never written, so the shader
# read whatever scratch held. MercuryPoster's postVertex takes its six corners from such an array: on the T880 every
# vertex landed on one point and no pixel was drawn (boot-18k41..43). The value is written at the top of the entry
# point, before the static initializers run, with the frontend's own layout (air_layout.c).
change('global initializers: bytes', 'air_to_nir.c',
       '''static void
run_static_initializers(struct air_ctx *c)
{''',
       '''/* HEROLTE: the bytes of a constant of type t at buf + off, in the module's layout. False when it cannot say
 * (a constant expression, which needs addresses this frontend does not have). */
static bool
herolte_const_bytes(const struct air_module *m, const struct air_value *v, const struct air_type *t, uint8_t *buf,
                    uint64_t size, uint64_t off)
{
   if (!v || v->kind != AIR_VALUE_CONSTANT)
      return false;
   const struct air_constant *k = (const struct air_constant *)v;
   switch (k->ckind) {
   case AIR_CONST_NULL:
   case AIR_CONST_UNDEF:
   case AIR_CONST_POISON:
      return true;   /* the buffer is zeroed */
   case AIR_CONST_INT:
   case AIR_CONST_FLOAT: {
      unsigned bytes = MAX2(1, DIV_ROUND_UP(air_type_bit_size(t), 8));
      if (bytes > 8 || off + bytes > size)
         return false;
      memcpy(buf + off, &k->u, bytes);   /* little endian, as the GPU */
      return true;
   }
   case AIR_CONST_AGGREGATE:
   case AIR_CONST_DATA:
      for (unsigned i = 0; i < k->num_elems; i++) {
         const struct air_type *et;
         uint64_t eo;
         if (t->kind == AIR_TYPE_STRUCT) {
            if (i >= t->num_members)
               return false;
            et = t->members[i];
            eo = off + air_struct_member_offset(m, t, i);
         } else if (t->kind == AIR_TYPE_ARRAY || t->kind == AIR_TYPE_VECTOR) {
            et = t->elem;
            eo = off + i * (t->kind == AIR_TYPE_ARRAY ? air_type_alloc_size(m, et)
                                                       : MAX2(1, air_type_bit_size(et) / 8));
         } else {
            return false;
         }
         if (k->ckind == AIR_CONST_DATA) {
            unsigned bytes = MAX2(1, DIV_ROUND_UP(air_type_bit_size(et), 8));
            if (bytes > 8 || eo + bytes > size)
               return false;
            memcpy(buf + eo, &k->data[i], bytes);
         } else if (!herolte_const_bytes(m, k->elems[i], et, buf, size, eo)) {
            return false;
         }
      }
      return true;
   default:
      return false;
   }
}

/* HEROLTE: every scratch global with an initializer gets it, in 32-bit words (bytes for a tail). */
static void
herolte_global_initializers(struct air_ctx *c)
{
   for (unsigned i = 0; i < c->m->num_globals; i++) {
      const struct air_global_plan *pl = &c->global_plan[i];
      const struct air_global *g = c->m->globals[i];
      if (pl->skip || pl->class != AIR_PTR_SCRATCH || !pl->has_offset || !g->init)
         continue;
      uint64_t size = air_type_alloc_size(c->m, g->value_type);
      if (!size || size > 65536)
         continue;
      uint8_t *buf = rzalloc_size(c->mem_ctx, size);
      if (!buf || !herolte_const_bytes(c->m, g->init, g->value_type, buf, size, 0))
         continue;   /* left to the static initializers, as before */
      uint64_t o = 0;
      for (; pl->offset % 4 == 0 && o + 4 <= size; o += 4) {
         uint32_t w;
         memcpy(&w, buf + o, 4);
         nir_store_scratch(&c->b, nir_imm_int(&c->b, w), nir_imm_int(&c->b, pl->offset + o), .align_mul = 4,
                           .write_mask = 1);
      }
      for (; o < size; o++)
         nir_store_scratch(&c->b, nir_imm_intN_t(&c->b, buf[o], 8), nir_imm_int(&c->b, pl->offset + o),
                           .align_mul = 1, .write_mask = 1);
   }
}

static void
run_static_initializers(struct air_ctx *c)
{
   herolte_global_initializers(c);''')

# 6. On the T880 (boot-18k41). pro24MainFragment's own sampler asks for filter::bicubic, which Scion refuses because
# Gallium has no such filter; a wallpaper is better sampled as linear than not drawn, which is what air_run does too.
change('bicubic sampled as linear: no refusal', 'air_metal.c',
       '''   if (a->mag_filter == AIR_SAMPLER_BICUBIC || a->min_filter == AIR_SAMPLER_BICUBIC) {
      say(why, why_size, "the shader's own sampler at index %u asks for filter::bicubic, "
                         "which neither MTLSamplerDescriptor nor this GPU has", index);
      return false;
   }
''',
       '''   /* HEROLTE: filter::bicubic is sampled as linear (the table below), as air_run does: MercuryPoster's
    * pro24MainFragment asks for it, and Gallium has no bicubic filter. */
''')
change('bicubic sampled as linear: table', 'air_metal.c',
       '''      [AIR_SAMPLER_LINEAR] = RWA_FILTER_LINEAR,
   };''',
       '''      [AIR_SAMPLER_LINEAR] = RWA_FILTER_LINEAR,
      [AIR_SAMPLER_BICUBIC] = RWA_FILTER_LINEAR,   /* HEROLTE */
   };''')

# 7. Midgard has no b2i8 ("MESA: error: Unhandled ALU op b2i8", shippou::one::compute, boot-18k41): the frontend's 8-bit
# integers made from booleans (uchar flags) are made at 32 bits and narrowed after, which Midgard and softpipe both have.
change('b2i8 at 32 bits: callback', 'air_metal.c',
       '''static void
finalize_for_gallium(nir_shader *nir, struct pipe_screen *screen, unsigned ubo_base)
{''',
       '''/* HEROLTE: which ALU instructions nir_lower_bit_size widens: b2i8, which Midgard cannot emit. */
static unsigned
herolte_widen_bit_size(const nir_instr *instr, void *data)
{
   (void)data;
   if (instr->type != nir_instr_type_alu)
      return 0;
   return nir_instr_as_alu(instr)->op == nir_op_b2i8 ? 32 : 0;
}

static void
finalize_for_gallium(nir_shader *nir, struct pipe_screen *screen, unsigned ubo_base)
{''')
change('b2i8 at 32 bits: pass', 'air_metal.c',
       '''   NIR_PASS(_, nir, nir_lower_system_values);
''',
       '''   NIR_PASS(_, nir, nir_lower_bit_size, herolte_widen_bit_size, NULL);   /* HEROLTE: b2i8 */
   NIR_PASS(_, nir, nir_lower_system_values);
''')

# 9. The b2i8 of 7 came back: Panfrost's own nir_opt_algebraic folds u2u8(b2i32(x)) into b2i8(x) again
# (boot-18k43, shippou::one::compute: "Unhandled ALU op b2i8" three times, then minutes in mir_ra). Midgard itself,
# after nir_lower_bool_to_int32 (no nir_opt_algebraic runs after it), makes b2i8(x) as (x & 1) narrowed one size at a
# time, which is how Midgard narrows (a move with a destination override per step).
change('Midgard b2i8: pass', '../../panfrost/midgard/midgard_compile.c',
       '''   /* We implement booleans as 32-bit 0/~0 */
   NIR_PASS(progress, nir, nir_lower_bool_to_int32);
''',
       '''   /* We implement booleans as 32-bit 0/~0 */
   NIR_PASS(progress, nir, nir_lower_bool_to_int32);
   NIR_PASS(progress, nir, nir_shader_instructions_pass, herolte_lower_b2i8, nir_metadata_control_flow, NULL);
''')
change('Midgard b2i8: callback', '../../panfrost/midgard/midgard_compile.c',
       '''static void
optimise_nir(nir_shader *nir, unsigned quirks, bool is_blend)
{''',
       '''/* HEROLTE: b2i8, which Midgard has no instruction for: (x & 1) at 32 bits, then 16, then 8. */
static bool
herolte_lower_b2i8(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_b2i8)
      return false;
   b->cursor = nir_before_instr(instr);
   nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
   if (x->bit_size != 32)
      x = nir_b2i32(b, x);
   else
      x = nir_iand_imm(b, x, 1);
   nir_def_replace(&alu->def, nir_u2u8(b, nir_u2u16(b, x)));
   return true;
}

static void
optimise_nir(nir_shader *nir, unsigned quirks, bool is_blend)
{''')

# 10. A fragment shader's 16-bit colour outputs (Metal's half4, f16vec4 FRAG_RESULT_DATA0) are written at 32 bits.
# Midgard's writeout hands the tile buffer 32-bit registers: on the T880 postFragment's half4 came back as
# (0.0007, 0.0078, nan, nan) in RGBA32Float -- the halves (x,y),(z,w=1.0 = 0x3c00) read as two floats (boot-18k44).
change('fragment outputs at 32 bits: callback', 'air_metal.c',
       '''/* HEROLTE: which ALU instructions nir_lower_bit_size widens''',
       '''/* HEROLTE: a fragment shader's 16-bit store_output made a 32-bit one, of the same base type. */
static bool
herolte_widen_fs_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   (void)data;
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   nir_alu_type t = nir_intrinsic_src_type(intr);
   if (nir_alu_type_get_type_size(t) != 16)
      return false;
   nir_alu_type base = nir_alu_type_get_base_type(t);
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *v = intr->src[0].ssa;
   v = base == nir_type_float ? nir_f2f32(b, v) : base == nir_type_int ? nir_i2i32(b, v) : nir_u2u32(b, v);
   nir_src_rewrite(&intr->src[0], v);
   nir_intrinsic_set_src_type(intr, base | 32);
   return true;
}

/* HEROLTE: which ALU instructions nir_lower_bit_size widens''')
change('fragment outputs at 32 bits: pass', 'air_metal.c',
       '''            type_size_vec4, nir_lower_io_use_interpolated_input_intrinsics);
   /*
    * B2L (B1L-0058)''',
       '''            type_size_vec4, nir_lower_io_use_interpolated_input_intrinsics);
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {   /* HEROLTE: 32-bit colour outputs */
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, herolte_widen_fs_output, nir_metadata_control_flow, NULL);
      nir_foreach_shader_out_variable(var, nir) {
         const struct glsl_type *t = var->type;
         if (!glsl_type_is_vector_or_scalar(t))
            continue;
         enum glsl_base_type bt = glsl_get_base_type(t);
         if (bt == GLSL_TYPE_FLOAT16 || bt == GLSL_TYPE_INT16 || bt == GLSL_TYPE_UINT16)
            var->type = glsl_vector_type(bt == GLSL_TYPE_FLOAT16 ? GLSL_TYPE_FLOAT :
                                         bt == GLSL_TYPE_INT16 ? GLSL_TYPE_INT : GLSL_TYPE_UINT,
                                         glsl_get_vector_elements(t));
      }
   }
   /*
    * B2L (B1L-0058)''')

# 11. A texture the fragment shader declares and the application left unbound reads zeros, as it does on Apple's GPUs,
# instead of refusing the draw. iOS 18's default wallpaper (MercuryPoster's fluidity style) binds texture 0 alone to
# fluidity::fragmentShader, which declares two: every frame of its second pass was refused ("reads texture 1 and 1
# texture was bound", boot-18k49) and only the first pass reached the screen. A 1x1 texture of zeros of the declared
# kind and element type goes in each such slot (ios-b1lte did the same for SpringBoard, B1L-0228/0229).
change('unbound textures read zeros: helpers', 'air_metal.c',
       '''int
rwa_render_draw(struct rwa_render *render, const struct rwa_draw *draw,
                char *why, size_t why_size)
{''',
       '''/* HEROLTE: a 1x1 texture of zeros of one kind and element type, made once per device. */
static struct rwa_texture *
herolte_zero_texture(struct rwa_device *device, unsigned type, nir_alu_type element, bool shadow)
{
   static struct { struct rwa_device *device; unsigned type, format; struct rwa_texture *t; } made[24];
   static unsigned nmade;
   /* RGBA8Unorm, RGBA8Uint, RGBA8Sint; Depth32Float for a depth2d a comparison reads */
   unsigned format = shadow ? 252 : element == nir_type_uint ? 73 : element == nir_type_int ? 74 : 70;
   for (unsigned i = 0; i < nmade; i++)
      if (made[i].device == device && made[i].type == type && made[i].format == format)
         return made[i].t;
   if (nmade == ARRAY_SIZE(made))
      return NULL;
   bool cube = type == RWA_TYPE_CUBE || type == RWA_TYPE_CUBE_ARRAY;
   bool ms = type == RWA_TYPE_2D_MULTISAMPLE || type == RWA_TYPE_2D_MULTISAMPLE_ARRAY;
   struct rwa_texture_shape shape = {
      .pixel_format = format, .type = type, .width = 1, .height = 1, .depth = 1, .array_length = 1,
      .mip_levels = 1, .sample_count = ms ? 4 : 1, .usage = 1,   /* MTLTextureUsageShaderRead */
   };
   char why[256];
   struct rwa_texture *t = rwa_texture_create(device, &shape, why, sizeof(why));
   if (!t) {
      fprintf(stderr, "herolte: no zero texture of type %u, format %u: %s\\n", type, format, why);
      return NULL;
   }
   if (!shadow && !ms) {
      static const uint32_t zero[4];
      const unsigned origin[3] = { 0, 0, 0 }, size[3] = { 1, 1, 1 };
      for (unsigned layer = 0; layer < (cube ? 6u : 1u); layer++)
         rwa_texture_write(t, 0, layer, origin, size, zero, 0, why, sizeof(why));
   }
   made[nmade].device = device;
   made[nmade].type = type;
   made[nmade].format = format;
   made[nmade].t = t;
   nmade++;
   return t;
}

/* HEROLTE: *out is *in, with a zero texture in every declared, unbound texture slot. */
static void
herolte_fill_unbound(struct rwa_device *device, const struct air_shader_info *info,
                     const struct rwa_slot *slots, const struct rwa_bindings *in,
                     struct rwa_bindings *out, struct rwa_texture **storage)
{
   bool changed = false;
   unsigned count = in->texture_count;
   *out = *in;
   for (unsigned i = 0; i < info->num_resources; i++) {
      const struct air_resource *r = &info->resources[i];
      if (r->kind != AIR_RESOURCE_TEXTURE || r->argbuf_set != ~0u || r->index >= RWA_MAX_TEXTURES)
         continue;
      if (r->index < in->texture_count && in->textures[r->index])
         continue;
      if (!changed) {
         memset(storage, 0, RWA_MAX_TEXTURES * sizeof(*storage));
         for (unsigned k = 0; k < in->texture_count && k < RWA_MAX_TEXTURES; k++)
            storage[k] = in->textures[k];
         changed = true;
      }
      const struct rwa_slot *s = &slots[r->index];
      unsigned type = RWA_TYPE_2D;
      if (s->shape_known && !metal_texture_type(s->dim, s->is_array, &type))
         type = RWA_TYPE_2D;
      nir_alu_type element = nir_type_float;
      const char *word;
      if (!slot_element(s, &element, &word, NULL))
         element = nir_type_float;
      storage[r->index] = herolte_zero_texture(device, type, element, s->shadow);
      count = MAX2(count, r->index + 1);
   }
   if (changed) {
      out->textures = storage;
      out->texture_count = count;
   }
}

int
rwa_render_draw(struct rwa_render *render, const struct rwa_draw *draw,
                char *why, size_t why_size)
{
   /* HEROLTE: the fragment stage's unbound textures read zeros (herolte_fill_unbound) */
   struct rwa_draw herolte_draw;
   struct rwa_texture *herolte_ftex[RWA_MAX_TEXTURES];
   if (draw) {
      herolte_draw = *draw;
      herolte_fill_unbound(render->device, &render->finfo, render->frag_slots, &draw->fragment,
                           &herolte_draw.fragment, herolte_ftex);
      draw = &herolte_draw;
   }''')

# 12. 8- and 16-bit loads from constant buffers, made as a 32-bit load of the aligned word, shifted and narrowed.
# fluidity::sdfFragmentShader picks the channel of its SDF from a `bool` of its uniforms (an 8-bit load_ubo at offset
# 8): on the T880 every draw went to R and G stayed 0 (boot-18k53, the RG32Float attachment read back), so the second
# pass, which reads G, drew no shape. Midgard reads the whole word for such a load, and the bytes beside the bool made
# the comparison with 0 fail. Every `bool`, `uchar`, `short` of a constant buffer goes through here.
change('narrow constant-buffer loads: callback', 'air_metal.c',
       '''/* HEROLTE: a fragment shader's 16-bit store_output made a 32-bit one, of the same base type. */''',
       '''/* HEROLTE: an 8- or 16-bit load_ubo as 32-bit loads of the words that hold it, each byte or half shifted out. */
static bool
herolte_widen_ubo_load(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   (void)data;
   if (intr->intrinsic != nir_intrinsic_load_ubo || intr->def.bit_size >= 32)
      return false;
   unsigned bits = intr->def.bit_size, bytes = bits / 8;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *block = intr->src[0].ssa, *offset = intr->src[1].ssa;
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < intr->def.num_components; i++) {
      nir_def *at = nir_iadd_imm(b, offset, i * bytes);
      nir_def *word = nir_load_ubo(b, 1, 32, block, nir_iand_imm(b, at, ~3u), .access = nir_intrinsic_access(intr),
                                   .align_mul = 4, .align_offset = 0, .range_base = 0, .range = ~0u);
      nir_def *shift = nir_ishl_imm(b, nir_iand_imm(b, at, 3), 3);
      comps[i] = nir_u2uN(b, nir_ushr(b, word, shift), bits);
   }
   nir_def_replace(&intr->def, nir_vec(b, comps, intr->def.num_components));
   return true;
}

/* HEROLTE: a fragment shader's 16-bit store_output made a 32-bit one, of the same base type. */''')
change('narrow constant-buffer loads: pass', 'air_metal.c',
       '''   NIR_PASS(_, nir, nir_lower_bit_size, herolte_widen_bit_size, NULL);   /* HEROLTE: b2i8 */
''',
       '''   NIR_PASS(_, nir, nir_lower_bit_size, herolte_widen_bit_size, NULL);   /* HEROLTE: b2i8 */
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, herolte_widen_ubo_load, nir_metadata_control_flow,
            NULL);   /* HEROLTE: 8/16-bit constant-buffer loads */
''')

# 13. Function constants this device can answer by name. The pipeline is built from the unspecialised module, and
# Metal keeps no constant values on the function (boot-18k54: _functionConstantDictionary nil for MercuryPoster's), so
# every constant was 0: fluidity drew as on an iPad (isPhone). A bool constant named ...isPhone or ...isNotSimulator is
# true here; every other one is still 0.
change('function constants by name', 'air_to_nir.c',
       '''         for (unsigned k = 1; k < (node ? node->num_ops : 0); k++) {
            uint64_t idx;
            if (md_int(node, k, &idx)) {
               (*out)[num++].index = idx;
               break;
            }
         }''',
       '''         const char *fc_name = NULL;   /* HEROLTE: the last string before the index is the name */
         for (unsigned k = 1; k < (node ? node->num_ops : 0); k++) {
            uint64_t idx;
            if (md_str(node, k))
               fc_name = md_str(node, k);
            if (md_int(node, k, &idx)) {
               static const char *const yes[] = { "isPhone", "isNotSimulator" };
               (*out)[num].index = idx;
               for (unsigned y = 0; fc_name && y < ARRAY_SIZE(yes); y++) {
                  size_t n = strlen(fc_name), m = strlen(yes[y]);
                  if (n >= m && !strcmp(fc_name + n - m, yes[y]))
                     (*out)[num].bits = 1;
               }
               num++;
               break;
            }
         }''')

# 14. Constant-buffer loads at constant offsets moved to the top of the function, out of every if. Panfrost pushes such
# loads into uniform registers (B2L_PAN_PUSH_ALL); one it does not push is a LD_UBO, which on these Mali reads zeros
# for the driver-uploaded constant buffers (ios-b1lte B1L-0063). fluidity::sdfVertexShader reads its shapes' offsets
# inside the branch its bool picks: on the T880 every shape kept its rotation and lost its offset, all of them drawn
# about one point -- a fan instead of the fluid (boot-18k56, the SDF attachment saved and looked at on the PC). A load
# of this kind has no side effect and reads what it would read anywhere in the function.
change('constant-buffer loads hoisted: callback', 'air_metal.c',
       '''/* HEROLTE: an 8- or 16-bit load_ubo as 32-bit loads of the words that hold it, each byte or half shifted out. */''',
       '''/* HEROLTE: a load_ubo of a constant block and offset outside the first block, made again at the top of the function */
static bool
herolte_hoist_ubo_load(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   (void)data;
   if (intr->intrinsic != nir_intrinsic_load_ubo || !nir_src_is_const(intr->src[0]) ||
       !nir_src_is_const(intr->src[1]))
      return false;
   nir_function_impl *impl = nir_cf_node_get_function(&intr->instr.block->cf_node);
   if (intr->instr.block == nir_start_block(impl))
      return false;
   b->cursor = nir_before_impl(impl);
   nir_def *v = nir_load_ubo(b, intr->def.num_components, intr->def.bit_size,
                             nir_imm_int(b, nir_src_as_uint(intr->src[0])),
                             nir_imm_int(b, nir_src_as_uint(intr->src[1])),
                             .access = nir_intrinsic_access(intr), .align_mul = nir_intrinsic_align_mul(intr),
                             .align_offset = nir_intrinsic_align_offset(intr),
                             .range_base = nir_intrinsic_range_base(intr), .range = nir_intrinsic_range(intr));
   nir_def_replace(&intr->def, v);
   return true;
}

/* HEROLTE: an 8- or 16-bit load_ubo as 32-bit loads of the words that hold it, each byte or half shifted out. */''')
change('constant-buffer loads hoisted: pass', 'air_metal.c',
       '''            NULL);   /* HEROLTE: 8/16-bit constant-buffer loads */
''',
       '''            NULL);   /* HEROLTE: 8/16-bit constant-buffer loads */
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, herolte_hoist_ubo_load, nir_metadata_none,
            NULL);   /* HEROLTE: out of every if, to be pushed */
''')

# 21. Midgard's register allocator, one spill a round (boot 26k7k: backboardd on Metal spent 150 s and more in Midgard's
# compiler on QuartzCore's main fragment shader, A2Xghfc, ~75 000 NIR instructions in ~12 000 blocks, and never drew).
# mir_ra spills one node, then recomputes liveness and the whole interference graph, up to 1000 times; on the PC
# (gpu/mesa/hero-midcomp.c) that loop was where the time went. Each round now spills a batch picked from the same
# graph, 1, 2, 4 ... up to 64 (HERO_MIDGARD_SPILLS=N caps it; 1 is Mesa's own behaviour): a shader that needs one or
# two spills gets the same code as before, a huge one converges in tens of rounds instead of hundreds.
change('Midgard RA: spills a round', '../../panfrost/midgard/midgard_ra.c',
       '''   int iter_count = 1000; /* max iterations */
''',
       '''   int iter_count = 1000; /* max iterations */
   /* HEROLTE: spills a round, at most 4: the phone's A2Xghfc ran out of texture-class candidates with 8 or 64 */
   unsigned herolte_batch = 1, herolte_cap = 4;
   const char *herolte_spills = getenv("HERO_MIDGARD_SPILLS");
   if (herolte_spills && atoi(herolte_spills) > 0)
      herolte_cap = atoi(herolte_spills);
   /* which classes spill in batches (HERO_MIDGARD_BATCH_CLASSES, a mask of REG_CLASS_*): the special ones, whose
    * spills are moves into work registers. Batches of work spills (TLS) each bring new load/store conflicts, and on
    * QuartzCore's uber shaders ran into the 1000-round limit, or out of candidates when mixed with the others; with
    * the special classes alone fixed_frag_lph_cph/cpf allocate in ~65 rounds (275 one at a time) */
   unsigned herolte_classes = 0x1e;
   const char *herolte_bc = getenv("HERO_MIDGARD_BATCH_CLASSES");
   if (herolte_bc)
      herolte_classes = strtoul(herolte_bc, NULL, 0);
   herolte_midgard_ra_rounds = 0;
   herolte_midgard_ra_failed = false;
''')
change('Midgard RA: mark failed', '../../panfrost/midgard/midgard_ra.c',
       '''         } else if (spill_node == -1) {
            fprintf(stderr, "ERROR: Failed to choose spill node\\n");
            lcra_free(l);
            return;''',
       '''         } else if (spill_node == -1) {
            herolte_midgard_ra_failed = true;
            fprintf(stderr, "ERROR: Failed to choose spill node\\n");
            lcra_free(l);
            return;''')
change('Midgard RA: batch', '../../panfrost/midgard/midgard_ra.c',
       '''         } else {
            mir_spill_register(ctx, spill_node, l->spill_class, &spill_count);
         }
      }
''',
       '''         } else {
            mir_spill_register(ctx, spill_node, l->spill_class, &spill_count);
            /* HEROLTE: more of the best candidates of this same graph, ranked in one pass over it; the fills of the
             * ones just spilled are new indices, past this graph's nodes, so they cannot be picked */
            unsigned herolte_n = 0;
            if (herolte_batch > 1 && (herolte_classes & (1u << l->spill_class))) {
               unsigned *herolte_nodes = malloc(herolte_batch * sizeof(unsigned));
               herolte_n = herolte_best_spill_nodes(l, herolte_nodes, herolte_batch);
               for (unsigned k = 0; k < herolte_n; k++) {
                  if (herolte_nodes[k] != (unsigned)spill_node)
                     mir_spill_register(ctx, herolte_nodes[k], l->spill_class, &spill_count);
               }
               free(herolte_nodes);
            }
            if (getenv("HERO_MIDGARD_RA_LOG"))
               fprintf(stderr, "HEROLTE midgard RA: round %u, class %u, %u nodes, batch %u: %u spilled\\n",
                       herolte_midgard_ra_rounds, l->spill_class, l->node_count, herolte_batch, MAX2(herolte_n, 1));
            if (herolte_classes & (1u << l->spill_class))
               herolte_batch = MIN2(herolte_batch * 2, herolte_cap);
         }
      }
      herolte_midgard_ra_rounds++;
''')
change('Midgard RA: round count', '../../panfrost/midgard/midgard_ra.c',
       '''/* Run register allocation in a loop, spilling until we succeed */
''',
       '''#include <stdlib.h>
unsigned herolte_midgard_ra_rounds;   /* HEROLTE: for midgard_compile.c's timing line */
bool herolte_midgard_ra_failed;       /* HEROLTE: never cache a shader whose RA failed */

/* HEROLTE: the k spillable nodes of the failed class with the most benefit -- lcra_get_best_spill_node's measure
 * (Chaitin's: constraints over cost + 1) -- best first, from one pass over the graph; how many were found */
static unsigned
herolte_best_spill_nodes(struct lcra_state *l, unsigned *out, unsigned k)
{
   float *best = malloc(k * sizeof(float));
   unsigned n = 0;

   for (unsigned i = 0; i < l->node_count; ++i) {
      if (l->class[i] != l->spill_class || l->spill_cost[i] < 0)
         continue;
      unsigned constraints = lcra_count_constraints(l, i);   /* air-herolte 28 */
      float benefit = constraints / (float)(l->spill_cost[i] + 1);
      if (benefit <= 0.0)
         continue;
      if (n < k)
         n++;
      else if (benefit <= best[n - 1])
         continue;
      unsigned p = n - 1;
      while (p > 0 && best[p - 1] < benefit) {
         best[p] = best[p - 1];
         out[p] = out[p - 1];
         p--;
      }
      best[p] = benefit;
      out[p] = i;
   }
   free(best);
   return n;
}

/* Run register allocation in a loop, spilling until we succeed */
''')

# 22. Where a Midgard compile's time goes, one line on stderr for any shader over half a second (HERO_MIDGARD_TIME=1:
# every shader), plus a portable Midgard shader cache (<sha1>.mid) keyed on post-optimise_nir NIR + scalar inputs so
# compiled shaders survive libhakiosair rebuilds and can be pre-baked on a host Mac and delivered via the drop zone.
change('Midgard timing: clock', '../../panfrost/midgard/midgard_compile.c',
       '''void
midgard_compile_shader_nir(nir_shader *nir,
                           const struct panfrost_compile_inputs *inputs,
                           struct util_dynarray *binary,
                           struct pan_shader_info *info)
{
   midgard_debug = debug_get_option_midgard_debug();
''',
       '''#include <unistd.h>
#include <errno.h>
#include <pthread.h>
#include "compiler/nir/nir_serialize.h"
#include "util/blob.h"
#include "util/mesa-sha1.h"
#include "util/os_time.h"
extern unsigned herolte_midgard_ra_rounds;
extern bool herolte_midgard_ra_failed;

/* HEROLTE: serialize huge shader compiles so concurrent threads (e.g. backboardd 200% CPU) don't duplicate
 * A2Xghfc work, overheat the SoC, or miss the cache hit produced by the first thread. */
static pthread_mutex_t herolte_big_lock = PTHREAD_MUTEX_INITIALIZER;

/* HEROLTE: portable Midgard compiled-shader cache (<sha1>.mid), independent of LC_UUID and host/device arch */
struct herolte_mid_hdr {
   uint32_t magic;
   uint32_t version;
   uint32_t info_size;
   uint32_t bin_size;
};

static void
herolte_mkdir_p(const char *dir)
{
   char buf[512];
   size_t len = strlen(dir);
   if (!len || len >= sizeof(buf))
      return;
   memcpy(buf, dir, len + 1);
   for (char *p = buf + 1; *p; p++) {
      if (*p == '/') {
         *p = 0;
         mkdir(buf, 0777);
         *p = '/';
      }
   }
   mkdir(buf, 0777);
}

static void
herolte_mid_key(nir_shader *nir, const struct panfrost_compile_inputs *inputs, char hex[41])
{
   struct blob b;
   blob_init(&b);
   nir_serialize(&b, nir, true);
   struct mesa_sha1 sha;
   _mesa_sha1_init(&sha);
   _mesa_sha1_update(&sha, "herolte-midgard-v2", 18);
   _mesa_sha1_update(&sha, b.data, b.size);
   uint32_t gpu_id = inputs->gpu_id;
   uint8_t flags[3] = { inputs->is_blend ? 1 : 0, inputs->is_blit ? 1 : 0, inputs->no_idvs ? 1 : 0 };
   uint32_t nr_samples = inputs->blend.nr_samples;
   uint64_t blend_desc = inputs->blend.bifrost_blend_desc;
   uint32_t view_mask = inputs->view_mask;
   uint32_t pushable = inputs->pushable_ubos;
   uint32_t fixed_var = inputs->fixed_varying_mask;
   _mesa_sha1_update(&sha, &gpu_id, sizeof(gpu_id));
   _mesa_sha1_update(&sha, flags, sizeof(flags));
   _mesa_sha1_update(&sha, &nr_samples, sizeof(nr_samples));
   _mesa_sha1_update(&sha, &blend_desc, sizeof(blend_desc));
   _mesa_sha1_update(&sha, &view_mask, sizeof(view_mask));
   _mesa_sha1_update(&sha, &pushable, sizeof(pushable));
   _mesa_sha1_update(&sha, &fixed_var, sizeof(fixed_var));
   unsigned char digest[20];
   _mesa_sha1_final(&sha, digest);
   _mesa_sha1_format(hex, digest);
   blob_finish(&b);
}

static bool
herolte_mid_load(const char *path, struct pan_shader_info *info, struct util_dynarray *binary)
{
   FILE *f = fopen(path, "rb");
   if (!f)
      return false;
   struct herolte_mid_hdr hdr;
   if (fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != 0x484d4944u || hdr.version != 1 ||
       hdr.info_size != sizeof(*info) || hdr.bin_size > (32u << 20)) {
      fclose(f);
      return false;
   }
   struct pan_shader_info tmp_info;
   if (fread(&tmp_info, sizeof(tmp_info), 1, f) != 1) {
      fclose(f);
      return false;
   }
   uint8_t *buf = hdr.bin_size ? malloc(hdr.bin_size) : NULL;
   if (hdr.bin_size && (!buf || fread(buf, 1, hdr.bin_size, f) != hdr.bin_size)) {
      free(buf);
      fclose(f);
      return false;
   }
   fclose(f);
   memcpy(info, &tmp_info, sizeof(*info));
   if (hdr.bin_size) {
      memcpy(util_dynarray_grow(binary, uint8_t, hdr.bin_size), buf, hdr.bin_size);
      free(buf);
   }
   return true;
}

static bool
herolte_mid_store(const char *dir, const char *hex, const struct pan_shader_info *info,
                  const struct util_dynarray *binary)
{
   herolte_mkdir_p(dir);
   char tmp[640], dst[640];
   snprintf(tmp, sizeof(tmp), "%s/%s.mid.tmp.%d", dir, hex, (int)getpid());
   snprintf(dst, sizeof(dst), "%s/%s.mid", dir, hex);
   FILE *f = fopen(tmp, "wb");
   if (!f)
      return false;
   struct herolte_mid_hdr hdr = { 0x484d4944u, 1u, (uint32_t)sizeof(*info), (uint32_t)binary->size };
   bool ok = fwrite(&hdr, sizeof(hdr), 1, f) == 1 &&
             fwrite(info, sizeof(*info), 1, f) == 1 &&
             (binary->size == 0 || fwrite(binary->data, 1, binary->size, f) == binary->size);
   if (fclose(f) != 0)
      ok = false;
   if (ok && rename(tmp, dst) == 0)
      return true;
   unlink(tmp);
   return false;
}

void
midgard_compile_shader_nir(nir_shader *nir,
                           const struct panfrost_compile_inputs *inputs,
                           struct util_dynarray *binary,
                           struct pan_shader_info *info)
{
   midgard_debug = debug_get_option_midgard_debug();
   int64_t herolte_t0 = os_time_get_nano(), herolte_t1, herolte_t2, herolte_t3, herolte_t4;   /* HEROLTE: timing */
   unsigned herolte_mir_rounds = 0, herolte_nir = 0;
   bool herolte_cache_on = false;
   bool herolte_locked = false;
   const char *herolte_cache_dir = NULL;
   char herolte_hex[41] = "";
''')
change('Midgard timing: after NIR', '../../panfrost/midgard/midgard_compile.c',
       '''   /* Optimisation passes */
   optimise_nir(nir, ctx->quirks, inputs->is_blend);
''',
       '''   /* Optimisation passes */
   optimise_nir(nir, ctx->quirks, inputs->is_blend);
   herolte_t1 = os_time_get_nano();
   nir_foreach_function_impl(herolte_impl, nir) {
      nir_foreach_block(herolte_block, herolte_impl) {
         nir_foreach_instr(herolte_instr, herolte_block)
            herolte_nir++;
      }
   }
   if (herolte_nir >= 200) {
      pthread_mutex_lock(&herolte_big_lock);
      herolte_locked = true;
   }
   if (!getenv("HERO_MID_CACHE_DISABLE") && (herolte_nir >= 200 || getenv("HERO_MID_CACHE_ALL"))) {
      herolte_cache_dir = getenv("HERO_MID_CACHE_DIR");
      if (!herolte_cache_dir || !herolte_cache_dir[0])
         herolte_cache_dir = "/private/var/mobile/Library/Caches/herolte-mesa";
      herolte_mid_key(nir, inputs, herolte_hex);
      herolte_cache_on = true;
      char herolte_p1[640], herolte_p2[640];
      snprintf(herolte_p1, sizeof(herolte_p1), "%s/%s.mid", herolte_cache_dir, herolte_hex);
      snprintf(herolte_p2, sizeof(herolte_p2), "/private/var/herolte/midcache/%s.mid", herolte_hex);
      if (herolte_mid_load(herolte_p1, info, binary) || herolte_mid_load(herolte_p2, info, binary)) {
         fprintf(stderr, "HEROLTE midcache: HIT %s (%u NIR, %u B, %.2f ms)\\n",
                 herolte_hex, herolte_nir, binary->size, (os_time_get_nano() - herolte_t0) / 1e6);
         if (herolte_locked)
            pthread_mutex_unlock(&herolte_big_lock);
         _mesa_hash_table_u64_destroy(ctx->ssa_constants);
         ralloc_free(ctx);
         return;
      }
   }
''')
change('Midgard timing: MIR rounds', '../../panfrost/midgard/midgard_compile.c',
       '''   do {
      progress = false;
      progress |= midgard_opt_dead_code_eliminate(ctx);
''',
       '''   do {
      herolte_mir_rounds++;
      progress = false;
      progress |= midgard_opt_dead_code_eliminate(ctx);
''')
change('Midgard cache store', '../../panfrost/midgard/midgard_compile.c',
       '''   _mesa_hash_table_u64_destroy(ctx->ssa_constants);
   ralloc_free(ctx);
}''',
       '''   if (herolte_cache_on && !herolte_midgard_ra_failed && binary->size > 0) {
      if (herolte_mid_store(herolte_cache_dir, herolte_hex, info, binary))
         fprintf(stderr, "HEROLTE midcache: STORE %s (%u NIR, %u B, %.2f s)\\n",
                 herolte_hex, herolte_nir, binary->size, (os_time_get_nano() - herolte_t0) / 1e9);
   }
   if (herolte_locked)
      pthread_mutex_unlock(&herolte_big_lock);

   _mesa_hash_table_u64_destroy(ctx->ssa_constants);
   ralloc_free(ctx);
}''')
change('Midgard timing: line', '../../panfrost/midgard/midgard_compile.c',
       '''   /* Schedule! */
   midgard_schedule_program(ctx);
   mir_ra(ctx);
''',
       '''   /* Schedule! */
   herolte_t2 = os_time_get_nano();
   midgard_schedule_program(ctx);
   herolte_t3 = os_time_get_nano();
   mir_ra(ctx);
   herolte_t4 = os_time_get_nano();
   if (herolte_t4 - herolte_t0 > 500000000 || getenv("HERO_MIDGARD_TIME"))
      fprintf(stderr, "HEROLTE midgard: %s, %u NIR instructions, %u blocks: NIR %.2f s, MIR %.2f s (%u rounds), "
              "schedule %.2f s, RA %.2f s (%u rounds, %u spills, %u fills), %.2f s\\n",
              gl_shader_stage_name(ctx->stage), herolte_nir, ctx->block_count, (herolte_t1 - herolte_t0) / 1e9,
              (herolte_t2 - herolte_t1) / 1e9, herolte_mir_rounds, (herolte_t3 - herolte_t2) / 1e9,
              (herolte_t4 - herolte_t3) / 1e9, herolte_midgard_ra_rounds, ctx->spills, ctx->fills,
              (herolte_t4 - herolte_t0) / 1e9);
''')

# 25. lcra_solve assigns registers greedily in node-number order. After scheduling the program is linear, and the
# temporaries spilling makes get the highest numbers though they live anywhere: in the two load/store registers (r26,
# r27) that order fragments them, and RA "fails" where a colouring exists -- on the PC, QuartzCore's uber shader
# alternated work-class spills with one load/store spill a round for 450+ rounds, or ran out of load/store candidates
# with batches ("Failed to choose spill node"). Greedy by first appearance in the program is what an interval graph
# wants: try that order first, then lcra_solve's own (HERO_MIDGARD_RA_ORDER=0: only lcra_solve's).
change('Midgard RA: program order', '../../panfrost/midgard/midgard_ra.c',
       '''   mir_compute_interference(ctx, l);

   *spilled = !lcra_solve(l);
   return l;
}''',
       '''   mir_compute_interference(ctx, l);

   /* HEROLTE: program-order solver directly (skip redundant second lcra_solve on failing rounds unless TRY_BOTH=1) */
   const char *herolte_order = getenv("HERO_MIDGARD_RA_ORDER");
   if (!(herolte_order && herolte_order[0] == '0')) {
      if (herolte_solve_in_program_order(ctx, l)) {
         *spilled = false;
         return l;
      }
      if (l->spill_class == REG_CLASS_WORK && !getenv("HERO_MIDGARD_TRY_BOTH")) {
         *spilled = true;
         return l;
      }
   }
   *spilled = !lcra_solve(l);
   return l;
}''')
change('Midgard RA: program order solver', '../../panfrost/midgard/midgard_ra.c',
       '''static struct lcra_state *
allocate_registers(compiler_context *ctx, bool *spilled)
{''',
       '''#include <string.h>
#include "util/bitset.h"

/* HEROLTE: lcra.c's 1-pass bitmask node colorer (exported by air-herolte 28) */
static bool
herolte_solve_in_program_order(compiler_context *ctx, struct lcra_state *l)
{
   unsigned n = l->node_count, count = 0;
   unsigned *order = malloc(n * sizeof(unsigned));
   unsigned *saved = malloc(n * sizeof(unsigned));
   BITSET_WORD *seen = calloc(BITSET_WORDS(n), sizeof(BITSET_WORD));
   bool ok = true;

   memcpy(saved, l->solutions, n * sizeof(unsigned));
   mir_foreach_instr_global(ctx, ins) {
      unsigned nodes[1 + MIR_SRC_COUNT] = { ins->dest };
      for (unsigned s = 0; s < MIR_SRC_COUNT; s++)
         nodes[1 + s] = ins->src[s];
      for (unsigned k = 0; k < 1 + MIR_SRC_COUNT; k++) {
         if (nodes[k] < n && !BITSET_TEST(seen, nodes[k])) {
            BITSET_SET(seen, nodes[k]);
            order[count++] = nodes[k];
         }
      }
   }
   for (unsigned i = 0; i < n; i++)
      if (!BITSET_TEST(seen, i))
         order[count++] = i;

   for (unsigned o = 0; o < count && ok; ++o) {
      unsigned step = order[o];
      if (l->solutions[step] != ~0 || l->alignment[step] == 0)
         continue;

      if (!lcra_color_node(l, step)) {
         l->solutions[step] = ~0;
         l->spill_class = l->class[step];
         ok = false;
      }
   }
   if (!ok)
      memcpy(l->solutions, saved, n * sizeof(unsigned));
   free(order);
   free(saved);
   free(seen);
   return ok;
}

static struct lcra_state *
allocate_registers(compiler_context *ctx, bool *spilled)
{''')

# 26. The frontend lays every alloca out in scratch memory. QuartzCore's uber shader has 240 bytes of it: a table of
# 16-byte entries from byte 84 on, indexed at run time, and below it bytes reached only at constant offsets (8-bit flags
# stored and read back, 336 stores). On Midgard every scratch access is a load/store whose operand has to sit in r26/r27,
# and those flags, live for long stretches, are what RA could not place (boot 26k7k's shader on the PC, "Failed to
# choose spill node"). Accesses at constant offsets below the lowest base of any run-time-indexed access (an access
# from an alloca's base stays in that alloca, and allocas are laid out in order) become function_temp variables, one
# per (offset, size) when nothing else overlaps it, and nir_lower_vars_to_ssa makes them values.
change('scratch at constant offsets to variables: pass', 'air_to_nir.c',
       '''   nir_index_ssa_defs(nir_shader_get_entrypoint(c.nir));
''',
       '''   {
      void herolte_scratch_to_vars(nir_shader *nir);   /* HEROLTE, below */
      herolte_scratch_to_vars(c.nir);
   }
   nir_index_ssa_defs(nir_shader_get_entrypoint(c.nir));
''')
change('scratch at constant offsets to variables: function', 'air_to_nir.c',
       '''/* -- HEROLTE: calls through a function number''',
       '''/* -- HEROLTE: scratch reached only at constant offsets, as variables (air-herolte.py 26) -- */
#include <stdlib.h>
#include "util/u_dynarray.h"

/* the constants an offset adds up to, the rest taken as >= 0 */
static unsigned
herolte_const_part(nir_scalar s, unsigned depth)
{
   if (nir_scalar_is_const(s))
      return nir_scalar_as_uint(s);
   if (depth < 8 && nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iadd)
      return herolte_const_part(nir_scalar_chase_alu_src(s, 0), depth + 1) +
             herolte_const_part(nir_scalar_chase_alu_src(s, 1), depth + 1);
   return 0;
}

struct herolte_scratch_access {
   nir_intrinsic_instr *intr;
   unsigned offset, bytes, bits, comps;
   bool ok;
   nir_variable *var;
};

void herolte_scratch_to_vars(nir_shader *nir);
void
herolte_scratch_to_vars(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   struct util_dynarray list;
   unsigned limit = ~0u;

   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_copy_prop);
   util_dynarray_init(&list, NULL);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         bool store = intr->intrinsic == nir_intrinsic_store_scratch;
         if (!store && intr->intrinsic != nir_intrinsic_load_scratch)
            continue;
         nir_src *off = &intr->src[store ? 1 : 0];
         if (!nir_src_is_const(*off)) {
            limit = MIN2(limit, herolte_const_part(nir_get_scalar(off->ssa, 0), 0));
            continue;
         }
         unsigned bits = store ? nir_src_bit_size(intr->src[0]) : intr->def.bit_size;
         unsigned comps = store ? nir_src_num_components(intr->src[0]) : intr->def.num_components;
         struct herolte_scratch_access a = {
            .intr = intr, .offset = nir_src_as_uint(*off), .bytes = bits / 8 * comps, .bits = bits,
            .comps = comps, .ok = bits >= 8 && (!store || nir_intrinsic_write_mask(intr) == BITFIELD_MASK(comps)),
         };
         util_dynarray_append(&list, struct herolte_scratch_access, a);
      }
   }
   unsigned n = util_dynarray_num_elements(&list, struct herolte_scratch_access), moved = 0;
   struct herolte_scratch_access *acc = util_dynarray_begin(&list);
   for (unsigned i = 0; i < n; i++) {
      if (acc[i].offset + acc[i].bytes > limit)
         acc[i].ok = false;
      for (unsigned j = 0; j < i; j++) {
         bool overlap = acc[i].offset < acc[j].offset + acc[j].bytes && acc[j].offset < acc[i].offset + acc[i].bytes;
         bool same = acc[i].offset == acc[j].offset && acc[i].bits == acc[j].bits && acc[i].comps == acc[j].comps;
         if (overlap && !same)
            acc[i].ok = acc[j].ok = false;
      }
   }
   /* a group is moved only when every access of it can be */
   for (unsigned i = 0; i < n; i++) {
      for (unsigned j = 0; j < n && acc[i].ok; j++) {
         if (!acc[j].ok && acc[j].offset == acc[i].offset)
            acc[i].ok = false;
      }
   }
   nir_builder b = nir_builder_create(impl);
   for (unsigned i = 0; i < n; i++) {
      if (!acc[i].ok)
         continue;
      nir_variable *var = NULL;
      for (unsigned j = 0; j < i && !var; j++) {
         if (acc[j].ok && acc[j].offset == acc[i].offset)
            var = acc[j].var;
      }
      if (!var) {
         enum glsl_base_type t = acc[i].bits == 8 ? GLSL_TYPE_UINT8 : acc[i].bits == 16 ? GLSL_TYPE_UINT16 :
                                 acc[i].bits == 64 ? GLSL_TYPE_UINT64 : GLSL_TYPE_UINT;
         var = nir_local_variable_create(impl, glsl_vector_type(t, acc[i].comps), "herolte_scratch");
      }
      acc[i].var = var;
      b.cursor = nir_before_instr(&acc[i].intr->instr);
      if (acc[i].intr->intrinsic == nir_intrinsic_store_scratch) {
         nir_store_var(&b, var, acc[i].intr->src[0].ssa, BITFIELD_MASK(acc[i].comps));
         nir_instr_remove(&acc[i].intr->instr);
      } else {
         nir_def_replace(&acc[i].intr->def, nir_load_var(&b, var));
      }
      moved++;
   }
   util_dynarray_fini(&list);
   if (moved) {
      nir_metadata_preserve(impl, nir_metadata_control_flow);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   if (getenv("HERO_SCRATCH_LOG"))
      fprintf(stderr, "HEROLTE scratch: %u of %u constant-offset accesses moved to variables, run-time-indexed "
              "from byte %u\\n", moved, n, limit);
}

/* -- HEROLTE: calls through a function number''')

# 27. ios-b1lte's module dump (B1L-0086/0087, off since B1L-0110), back for one name: HERO_DUMP_MODULES=SUBSTRING in
# gl.env sends the AIR modules whose entry point contains it through our kernel log (herodrm_log; this kernel has no
# kern.hakios.say), as "B2LMOD" lines for ios-b1lte's scripts/extract-b2lmod.py. Boot 26k7m: QuartzCore's own
# specialisation of the uber shader, A2Xghfc, was still in mir_ra after 600 s on the phone, where the PC's generic
# fixed_frag_lph_cph takes 25 s; the PC needs that module.
change('module dump by name: switch', 'air_metal.c',
       '''   if (1)
      return;   /* B2L (B1L-0110): off */
   static int in_bbd = -1;
   static unsigned modules;
''',
       '''   const char *herolte_want = getenv("HERO_DUMP_MODULES");   /* HEROLTE: these only */
   if (!herolte_want || !herolte_want[0] || !entry || !strstr(entry, herolte_want))
      return;
   static int in_bbd = -1;
   static unsigned modules;
''')
change('module dump by name: kernel log', 'air_metal.c',
       '''         if (n > 0)
            (void)sysctlbyname("kern.hakios.say", NULL, NULL, line, (size_t)MIN2(n, (int)sizeof(line) - 1));
         if ((c & 31) == 31)
            usleep(2000);   /* a breath for the log's writer */
''',
       '''         if (n > 0) {   /* HEROLTE: our kernel log */
            static void (*herolte_log)(const char *, ...);
            if (!herolte_log)
               herolte_log = (void (*)(const char *, ...))dlsym(RTLD_DEFAULT, "herodrm_log");
            if (herolte_log)
               herolte_log("%s", line);
         }
         if ((c & 31) == 31)
            usleep(2000);   /* a breath for the log's writer */
''')
change('module dump by name: dlsym', 'air_metal.c',
       '''static void
b2l_dump_module(const char *kind, const char *entry, const void *bitcode, size_t size)
{''',
       '''#include <dlfcn.h>   /* HEROLTE: herodrm_log */
static void
b2l_dump_module(const char *kind, const char *entry, const void *bitcode, size_t size)
{''')

# 28. LCRA's interference as lists, not a matrix. lcra.c (Midgard's alone: Bifrost has its own in bi_ra.c) keeps an
# n x n array of 32-bit constraint words: for the phone's A2Xghfc (boot 26k7n, ~10 600 nodes) that is ~450 MB zeroed
# every RA round, and lcra_test_linear / lcra_count_constraints walk whole rows. On the PC the one-node-a-round runs it
# needs (special classes alone allocate there, 290-617 rounds) took 200-400 s, and the phone was ~10x slower. Each
# node now keeps the (node, bits) pairs added for it, sorted and OR-merged when first read after an add.
def replace_function(name, path, signature, body):
    p = f'{AIR}/{path}'
    s = open(p).read()
    if body in s:
        done.append(f'{name} (already)')
        return
    i = s.find(signature)
    if i < 0 or s.count(signature) != 1:
        sys.exit(f'air-herolte: {name}: {path} is not as expected')
    start = s.rfind('\n', 0, s.rfind('\n', 0, i)) + 1   # the return type's line
    end = s.find('\n}\n', i) + 3
    open(p, 'w').write(s[:start] + body + s[end:])
    done.append(name)


change('LCRA lists: state', '../../panfrost/util/lcra.h',
       '''   uint32_t *linear;
''',
       '''   /* HEROLTE: per node, the (node, constraint bits) pairs added for it; sorted and merged by node when read after
    * an add (lcra.c herolte_merge), with the bits' count per node */
   struct lcra_edge {
      unsigned node;
      uint32_t mask;
   } **edges;
   unsigned *edge_count, *edge_cap, *constraints;
   bool *edge_merged;
''')
change('LCRA lists: prototypes', '../../panfrost/util/lcra.h',
       '''signed lcra_get_best_spill_node(struct lcra_state *l);
''',
       '''signed lcra_get_best_spill_node(struct lcra_state *l);

/* HEROLTE: for midgard_ra.c */
bool lcra_test_linear(struct lcra_state *l, unsigned *solutions, unsigned i);
bool lcra_color_node(struct lcra_state *l, unsigned step);
unsigned lcra_count_constraints(struct lcra_state *l, unsigned i);
''')
change('LCRA lists: alloc', '../../panfrost/util/lcra.c',
       '''   l->linear = calloc(sizeof(l->linear[0]), node_count * node_count);
''',
       '''   l->edges = calloc(sizeof(l->edges[0]), node_count);   /* HEROLTE */
   l->edge_count = calloc(sizeof(unsigned), node_count);
   l->edge_cap = calloc(sizeof(unsigned), node_count);
   l->constraints = calloc(sizeof(unsigned), node_count);
   l->edge_merged = calloc(sizeof(bool), node_count);
''')
change('LCRA lists: free', '../../panfrost/util/lcra.c',
       '''   free(l->linear);
''',
       '''   for (unsigned i = 0; i < l->node_count; i++)   /* HEROLTE */
      free(l->edges[i]);
   free(l->edges);
   free(l->edge_count);
   free(l->edge_cap);
   free(l->constraints);
   free(l->edge_merged);
''')
change('LCRA lists: add', '../../panfrost/util/lcra.c',
       '''   l->linear[j * l->node_count + i] |= constraint_fw;
   l->linear[i * l->node_count + j] |= constraint_bw;
''',
       '''   herolte_push(l, j, i, constraint_fw);   /* HEROLTE */
   herolte_push(l, i, j, constraint_bw);
''')
change('LCRA lists: push and merge', '../../panfrost/util/lcra.c',
       '''void
lcra_add_node_interference(struct lcra_state *l, unsigned i, unsigned cmask_i,''',
       '''/* HEROLTE: node i's pair (j, bits) */
static void
herolte_push(struct lcra_state *l, unsigned i, unsigned j, uint32_t mask)
{
   if (!mask)
      return;
   l->edge_merged[i] = false;
   if (l->edge_count[i] && l->edges[i][l->edge_count[i] - 1].node == j) {   /* the same pair again, as often */
      l->edges[i][l->edge_count[i] - 1].mask |= mask;
      return;
   }
   if (l->edge_count[i] == l->edge_cap[i]) {
      l->edge_cap[i] = l->edge_cap[i] ? l->edge_cap[i] * 2 : 8;
      l->edges[i] = realloc(l->edges[i], l->edge_cap[i] * sizeof(struct lcra_edge));
   }
   l->edges[i][l->edge_count[i]++] = (struct lcra_edge){ j, mask };
   l->edge_merged[i] = false;
}

static void
herolte_sort_edges(struct lcra_edge *e, unsigned n)
{
   /* Inline shellsort/insertion sort: zero indirect function-pointer overhead */
   if (n <= 24) {
      for (unsigned i = 1; i < n; i++) {
         struct lcra_edge key = e[i];
         unsigned j = i;
         while (j > 0 && e[j - 1].node > key.node) {
            e[j] = e[j - 1];
            j--;
         }
         e[j] = key;
      }
      return;
   }
   static const unsigned gaps[] = { 701, 301, 132, 57, 23, 10, 4, 1 };
   for (unsigned g = 0; g < 8; g++) {
      unsigned gap = gaps[g];
      if (gap >= n)
         continue;
      for (unsigned i = gap; i < n; i++) {
         struct lcra_edge key = e[i];
         unsigned j = i;
         while (j >= gap && e[j - gap].node > key.node) {
            e[j] = e[j - gap];
            j -= gap;
         }
         e[j] = key;
      }
   }
}

/* HEROLTE: node i's pairs sorted, one per node (bits OR-ed), and their bits counted */
static void
herolte_merge(struct lcra_state *l, unsigned i)
{
   if (l->edge_merged[i])
      return;
   struct lcra_edge *e = l->edges[i];
   unsigned n = l->edge_count[i], o = 0, count = 0;
   if (n > 1)
      herolte_sort_edges(e, n);
   for (unsigned k = 0; k < n; k++) {
      if (o && e[o - 1].node == e[k].node)
         e[o - 1].mask |= e[k].mask;
      else
         e[o++] = e[k];
   }
   for (unsigned k = 0; k < o; k++)
      count += util_bitcount(e[k].mask);
   l->edge_count[i] = o;
   l->constraints[i] = count;
   l->edge_merged[i] = true;
}

void
lcra_add_node_interference(struct lcra_state *l, unsigned i, unsigned cmask_i,''')
replace_function('LCRA lists: test', '../../panfrost/util/lcra.c',
                 'lcra_test_linear(struct lcra_state *l, unsigned *solutions, unsigned i)\n{',
                 '''bool
lcra_test_linear(struct lcra_state *l, unsigned *solutions, unsigned i)
{
   /* HEROLTE: node i's pairs only */
   herolte_merge(l, i);
   const struct lcra_edge *e = l->edges[i];
   signed constant = solutions[i];

   for (unsigned k = 0; k < l->edge_count[i]; ++k) {
      unsigned j = e[k].node;
      if (solutions[j] == ~0)
         continue;
      signed lhs = solutions[j] - constant;
      if (lhs < -15 || lhs > 15)
         continue;
      if (e[k].mask & (1 << (lhs + 15)))
         return false;
   }
   return true;
}

bool
lcra_color_node(struct lcra_state *l, unsigned step)
{
   unsigned _class = l->class[step];
   unsigned class_start = l->class_start[_class];
   unsigned BA = l->alignment[step];
   unsigned shift = (BA & 0xffff) - 1;
   unsigned bound = BA >> 16;
   unsigned P = bound >> shift;
   unsigned Q = l->modulus[step];
   unsigned r_max = l->class_size[_class];
   unsigned k_max = r_max >> shift;
   unsigned m_max = k_max / P;

   if (r_max <= 256) {
      herolte_merge(l, step);
      uint64_t blocked[4] = { 0, 0, 0, 0 };
      const struct lcra_edge *e = l->edges[step];
      unsigned ec = l->edge_count[step];
      unsigned *sol = l->solutions;

      for (unsigned k = 0; k < ec; ++k) {
         unsigned j = e[k].node;
         unsigned sj = sol[j];
         if (sj == ~0u)
            continue;
         int pos = (int)sj - (int)class_start;
         if (pos < -15 || pos >= (int)r_max + 15)
            continue;
         uint32_t rev = __builtin_bitreverse32(e[k].mask) >> 1;
         int lo = pos - 15;
         if (lo < 0) {
            rev >>= (-lo);
            lo = 0;
         }
         if (!rev || (unsigned)lo >= r_max)
            continue;
         unsigned w = (unsigned)lo >> 6;
         unsigned sh = (unsigned)lo & 63;
         blocked[w] |= ((uint64_t)rev) << sh;
         if (sh > 33 && w + 1 < 4)
            blocked[w + 1] |= ((uint64_t)rev) >> (64 - sh);
      }

      for (unsigned m = 0; m < m_max; ++m) {
         for (unsigned q = 0; q < Q; ++q) {
            unsigned c = (m * P + q) << shift;
            if (((blocked[c >> 6] >> (c & 63)) & 1ULL) == 0) {
               sol[step] = c + class_start;
               return true;
            }
         }
      }
      return false;
   }

   for (unsigned m = 0; m < m_max; ++m) {
      for (unsigned q = 0; q < Q; ++q) {
         l->solutions[step] = ((m * P + q) << shift) + class_start;
         if (lcra_test_linear(l, l->solutions, step))
            return true;
      }
   }
   return false;
}
''')
replace_function('LCRA lists: count', '../../panfrost/util/lcra.c',
                 'lcra_count_constraints(struct lcra_state *l, unsigned i)\n{',
                 '''unsigned
lcra_count_constraints(struct lcra_state *l, unsigned i)
{
   herolte_merge(l, i);   /* HEROLTE */
   return l->constraints[i];
}
''')

# 29. Midgard's liveness, which every RA round recomputes: sparse gen/kill summary + dirty-block fixed point +
# reusable thread-local slab (zero 132 MB calloc/madvise churn and zero dense 10k-node memcmp/memcpy passes).
replace_function('Midgard liveness: gen', '../../panfrost/util/pan_liveness.c',
                 'pan_liveness_gen(uint16_t *live, unsigned node, unsigned max, uint16_t mask)\n{',
                 '''typedef struct {
   uint32_t node;
   uint16_t mask;
} herolte_live_entry;

typedef struct {
   herolte_live_entry *entries;
   uint32_t count;
   uint32_t cap;
} herolte_live_list;

static _Thread_local struct {
   bool active;
   uint16_t *gen;
   uint16_t *kill;
   uint8_t *touched;
   uint32_t *tlist;
   uint32_t tn;
} herolte_lrec;

static _Thread_local struct {
   uint16_t *slab;
   size_t cap;
   uint32_t *dirty_off;
   size_t dirty_n;
   size_t dirty_cap;
   bool in_use;
   struct list_head *owner;
   void *sentinel;
} herolte_lslab;

static void
herolte_slab_clear_dirty(void)
{
   for (size_t i = 0; i < herolte_lslab.dirty_n; i++)
      herolte_lslab.slab[herolte_lslab.dirty_off[i]] = 0;
   herolte_lslab.dirty_n = 0;
}

static void
herolte_slab_release(void *ptr)
{
   if (herolte_lslab.in_use && herolte_lslab.sentinel == ptr) {
      herolte_slab_clear_dirty();
      herolte_lslab.in_use = false;
      herolte_lslab.owner = NULL;
      herolte_lslab.sentinel = NULL;
   }
}

static inline void
herolte_slab_or(size_t off, uint16_t val)
{
   if (!herolte_lslab.slab[off]) {
      if (herolte_lslab.dirty_n == herolte_lslab.dirty_cap) {
         herolte_lslab.dirty_cap = herolte_lslab.dirty_cap ? herolte_lslab.dirty_cap * 2 : 65536;
         herolte_lslab.dirty_off = realloc(herolte_lslab.dirty_off, herolte_lslab.dirty_cap * sizeof(uint32_t));
      }
      herolte_lslab.dirty_off[herolte_lslab.dirty_n++] = (uint32_t)off;
   }
   herolte_lslab.slab[off] |= val;
}

void
pan_liveness_gen(uint16_t *live, unsigned node, unsigned max, uint16_t mask)
{
   if (node >= max || !mask)
      return;

   if (herolte_lrec.active) {
      if (!herolte_lrec.touched[node]) {
         herolte_lrec.touched[node] = 1;
         herolte_lrec.tlist[herolte_lrec.tn++] = node;
      }
      herolte_lrec.gen[node] |= mask;
      return;
   }

   live[node] |= mask;
}
''')
replace_function('Midgard liveness: kill', '../../panfrost/util/pan_liveness.c',
                 'pan_liveness_kill(uint16_t *live, unsigned node, unsigned max, uint16_t mask)\n{',
                 '''void
pan_liveness_kill(uint16_t *live, unsigned node, unsigned max, uint16_t mask)
{
   if (node >= max || !mask)
      return;

   if (herolte_lrec.active) {
      if (!herolte_lrec.touched[node]) {
         herolte_lrec.touched[node] = 1;
         herolte_lrec.tlist[herolte_lrec.tn++] = node;
      }
      herolte_lrec.gen[node] &= ~mask;
      herolte_lrec.kill[node] |= mask;
      return;
   }

   live[node] &= ~mask;
}
''')
replace_function('Midgard liveness: live out', '../../panfrost/util/pan_liveness.c',
                 'liveness_block_live_out(pan_block *blk, unsigned temp_count)\n{',
                 '''static uint32_t
herolte_blk_find(pan_block **ht_k, uint32_t *ht_v, uint32_t ht_mask, pan_block *key)
{
   uintptr_t h = ((uintptr_t)key >> 4) * 2654435761u;
   uint32_t slot = (uint32_t)h & ht_mask;
   while (ht_k[slot] != NULL) {
      if (ht_k[slot] == key)
         return ht_v[slot];
      slot = (slot + 1) & ht_mask;
   }
   return ~0u;
}
''')
replace_function('Midgard liveness: block update', '../../panfrost/util/pan_liveness.c',
                 'liveness_block_update(pan_block *blk, unsigned temp_count,',
                 '''/* HEROLTE: liveness_block_update superseded by sparse fixed point in pan_compute_liveness */
''')
replace_function('Midgard liveness: passes', '../../panfrost/util/pan_liveness.c',
                 'pan_compute_liveness(struct list_head *blocks, unsigned temp_count,',
                 '''void
pan_compute_liveness(struct list_head *blocks, unsigned temp_count,
                     pan_liveness_update callback)
{
   pan_free_liveness(blocks);
   if (list_is_empty(blocks))
      return;

   uint32_t nblocks = 0;
   pan_block *first_blk = NULL;
   list_for_each_entry(pan_block, block, blocks, link) {
      if (!first_blk)
         first_blk = block;
      nblocks++;
   }

   if (temp_count == 0) {
      list_for_each_entry(pan_block, block, blocks, link) {
         block->live_in = rzalloc_array(block, uint16_t, 1);
         block->live_out = rzalloc_array(block, uint16_t, 1);
      }
      return;
   }

   /* Map pan_block* -> dense index 0..nblocks-1 */
   pan_block **blks = malloc(nblocks * sizeof(pan_block *));
   uint32_t ht_sz = 16;
   while (ht_sz < nblocks * 2)
      ht_sz <<= 1;
   uint32_t ht_mask = ht_sz - 1;
   pan_block **ht_k = calloc(ht_sz, sizeof(pan_block *));
   uint32_t *ht_v = malloc(ht_sz * sizeof(uint32_t));
   uint32_t bi = 0;
   list_for_each_entry(pan_block, block, blocks, link) {
      blks[bi] = block;
      uintptr_t h = ((uintptr_t)block >> 4) * 2654435761u;
      uint32_t slot = (uint32_t)h & ht_mask;
      while (ht_k[slot] != NULL)
         slot = (slot + 1) & ht_mask;
      ht_k[slot] = block;
      ht_v[slot] = bi;
      bi++;
   }

   herolte_live_list *bgen = calloc(nblocks, sizeof(herolte_live_list));
   herolte_live_list *bkill = calloc(nblocks, sizeof(herolte_live_list));
   herolte_live_list *blive = calloc(nblocks, sizeof(herolte_live_list));
   uint16_t *sg = calloc(temp_count, sizeof(uint16_t));
   uint16_t *sk = calloc(temp_count, sizeof(uint16_t));
   uint8_t *seen = calloc(temp_count, 1);
   uint32_t *tlist = malloc(temp_count * sizeof(uint32_t));

   /* Phase 1: summarize gen/kill per block in one linear pass */
   herolte_lrec.active = true;
   herolte_lrec.gen = sg;
   herolte_lrec.kill = sk;
   herolte_lrec.touched = seen;
   herolte_lrec.tlist = tlist;
   for (uint32_t b = 0; b < nblocks; b++) {
      pan_block *blk = blks[b];
      herolte_lrec.tn = 0;
      pan_foreach_instr_in_block_rev(blk, ins)
         callback(NULL, (void *)ins, temp_count);
      uint32_t ng = 0, nk = 0;
      for (uint32_t i = 0; i < herolte_lrec.tn; i++) {
         uint32_t n = tlist[i];
         if (sg[n]) ng++;
         if (sk[n]) nk++;
      }
      if (ng) {
         bgen[b].entries = malloc(ng * sizeof(herolte_live_entry));
         bgen[b].count = bgen[b].cap = ng;
         blive[b].entries = malloc(ng * sizeof(herolte_live_entry));
         blive[b].count = blive[b].cap = ng;
      }
      if (nk) {
         bkill[b].entries = malloc(nk * sizeof(herolte_live_entry));
         bkill[b].count = bkill[b].cap = nk;
      }
      uint32_t gi = 0, ki = 0;
      for (uint32_t i = 0; i < herolte_lrec.tn; i++) {
         uint32_t n = tlist[i];
         if (sg[n]) {
            bgen[b].entries[gi] = (herolte_live_entry){ n, sg[n] };
            blive[b].entries[gi] = (herolte_live_entry){ n, sg[n] };
            gi++;
         }
         if (sk[n])
            bkill[b].entries[ki++] = (herolte_live_entry){ n, sk[n] };
         sg[n] = 0;
         sk[n] = 0;
         seen[n] = 0;
      }
   }
   herolte_lrec.active = false;

   /* Phase 2: sparse fixed point in reverse program order over dirty blocks */
   uint8_t *dirty = malloc(nblocks);
   memset(dirty, 1, nblocks);
   bool progress;
   do {
      progress = false;
      for (int b = (int)nblocks - 1; b >= 0; b--) {
         if (!dirty[b])
            continue;
         dirty[b] = 0;
         pan_block *blk = blks[b];
         uint32_t sn = 0;

         pan_foreach_successor(blk, succ) {
            uint32_t si = herolte_blk_find(ht_k, ht_v, ht_mask, succ);
            if (si == ~0u)
               continue;
            herolte_live_entry *e = blive[si].entries;
            uint32_t ec = blive[si].count;
            for (uint32_t i = 0; i < ec; i++) {
               uint32_t n = e[i].node;
               if (!seen[n]) {
                  seen[n] = 1;
                  tlist[sn++] = n;
               }
               sg[n] |= e[i].mask;
            }
         }
         for (uint32_t i = 0; i < bkill[b].count; i++) {
            uint32_t n = bkill[b].entries[i].node;
            if (seen[n])
               sg[n] &= ~bkill[b].entries[i].mask;
         }
         for (uint32_t i = 0; i < bgen[b].count; i++) {
            uint32_t n = bgen[b].entries[i].node;
            if (!seen[n]) {
               seen[n] = 1;
               tlist[sn++] = n;
            }
            sg[n] |= bgen[b].entries[i].mask;
         }

         uint32_t nz = 0;
         for (uint32_t i = 0; i < sn; i++)
            if (sg[tlist[i]])
               nz++;
         bool changed = (nz != blive[b].count);
         if (!changed) {
            for (uint32_t i = 0; i < blive[b].count; i++) {
               if (sg[blive[b].entries[i].node] != blive[b].entries[i].mask) {
                  changed = true;
                  break;
               }
            }
         }
         if (changed) {
            if (nz > blive[b].cap) {
               blive[b].cap = nz < 16 ? 16 : nz * 2;
               blive[b].entries = realloc(blive[b].entries, blive[b].cap * sizeof(herolte_live_entry));
            }
            uint32_t oi = 0;
            for (uint32_t i = 0; i < sn; i++) {
               uint32_t n = tlist[i];
               if (sg[n])
                  blive[b].entries[oi++] = (herolte_live_entry){ n, sg[n] };
            }
            blive[b].count = oi;
            progress = true;
            pan_foreach_predecessor(blk, pred) {
               uint32_t pi = herolte_blk_find(ht_k, ht_v, ht_mask, pred);
               if (pi != ~0u)
                  dirty[pi] = 1;
            }
         }
         for (uint32_t i = 0; i < sn; i++) {
            uint32_t n = tlist[i];
            sg[n] = 0;
            seen[n] = 0;
         }
      }
   } while (progress);

   /* Phase 3: materialize dense live_in/live_out into the reusable thread-local slab */
   size_t need = (size_t)nblocks * 2 * (size_t)temp_count;
   bool use_slab = !herolte_lslab.in_use && need <= 0xffffffffu;
   if (use_slab) {
      herolte_slab_clear_dirty();
      if (need > herolte_lslab.cap) {
         free(herolte_lslab.slab);
         herolte_lslab.slab = calloc(need, sizeof(uint16_t));
         herolte_lslab.cap = need;
      }
      herolte_lslab.in_use = true;
      herolte_lslab.owner = blocks;
      void *parent = ralloc_parent(first_blk);
      herolte_lslab.sentinel = ralloc_size(parent ? parent : first_blk, 1);
      ralloc_set_destructor(herolte_lslab.sentinel, herolte_slab_release);
      for (uint32_t b = 0; b < nblocks; b++) {
         pan_block *blk = blks[b];
         size_t off_in = ((size_t)b * 2) * temp_count;
         size_t off_out = ((size_t)b * 2 + 1) * temp_count;
         blk->live_in = herolte_lslab.slab + off_in;
         blk->live_out = herolte_lslab.slab + off_out;
         for (uint32_t i = 0; i < blive[b].count; i++)
            herolte_slab_or(off_in + blive[b].entries[i].node, blive[b].entries[i].mask);
         pan_foreach_successor(blk, succ) {
            uint32_t si = herolte_blk_find(ht_k, ht_v, ht_mask, succ);
            if (si == ~0u)
               continue;
            herolte_live_entry *e = blive[si].entries;
            uint32_t ec = blive[si].count;
            for (uint32_t i = 0; i < ec; i++)
               herolte_slab_or(off_out + e[i].node, e[i].mask);
         }
      }
   } else {
      for (uint32_t b = 0; b < nblocks; b++) {
         pan_block *blk = blks[b];
         blk->live_in = rzalloc_array(blk, uint16_t, temp_count);
         blk->live_out = rzalloc_array(blk, uint16_t, temp_count);
         for (uint32_t i = 0; i < blive[b].count; i++)
            blk->live_in[blive[b].entries[i].node] = blive[b].entries[i].mask;
         pan_foreach_successor(blk, succ) {
            uint32_t si = herolte_blk_find(ht_k, ht_v, ht_mask, succ);
            if (si == ~0u)
               continue;
            herolte_live_entry *e = blive[si].entries;
            uint32_t ec = blive[si].count;
            for (uint32_t i = 0; i < ec; i++)
               blk->live_out[e[i].node] |= e[i].mask;
         }
      }
   }

   for (uint32_t b = 0; b < nblocks; b++) {
      free(bgen[b].entries);
      free(bkill[b].entries);
      free(blive[b].entries);
   }
   free(bgen);
   free(bkill);
   free(blive);
   free(dirty);
   free(sg);
   free(sk);
   free(seen);
   free(tlist);
   free(ht_k);
   free(ht_v);
   free(blks);
}
''')
replace_function('Midgard liveness: free', '../../panfrost/util/pan_liveness.c',
                 'pan_free_liveness(struct list_head *blocks)\n{',
                 '''void
pan_free_liveness(struct list_head *blocks)
{
   if (herolte_lslab.in_use && herolte_lslab.owner == blocks) {
      void *s = herolte_lslab.sentinel;
      herolte_slab_clear_dirty();
      herolte_lslab.in_use = false;
      herolte_lslab.owner = NULL;
      herolte_lslab.sentinel = NULL;
      if (s)
         ralloc_free(s);
      list_for_each_entry(pan_block, block, blocks, link) {
         block->live_in = NULL;
         block->live_out = NULL;
      }
      return;
   }
   list_for_each_entry(pan_block, block, blocks, link) {
      if (block->live_in)
         ralloc_free(block->live_in);

      if (block->live_out)
         ralloc_free(block->live_out);

      block->live_in = NULL;
      block->live_out = NULL;
   }
}
''')

# 30. mir_compute_interference, every RA round: hoist scratch buffers outside mir_foreach_block (eliminating 1.4M
# mem_dup/malloc/free calls), scan live_out 4x uint16_t at a time via uint64_t, and keep live nodes as a compact list.
change('Midgard interference: hoist buffers', '../../panfrost/midgard/midgard_ra.c',
       '''   /* Now that every block has live_in/live_out computed, we can determine
    * interference by walking each block linearly. Take live_out at the
    * end of each block and walk the block backwards. */

   mir_foreach_block(ctx, _blk) {''',
       '''   /* Now that every block has live_in/live_out computed, we can determine
    * interference by walking each block linearly. Take live_out at the
    * end of each block and walk the block backwards. */
   unsigned herolte_tc = MAX2(ctx->temp_count, 1);
   uint16_t *live = calloc(herolte_tc, sizeof(uint16_t));
   unsigned *herolte_list = malloc(herolte_tc * sizeof(unsigned));
   unsigned *herolte_pos = malloc(herolte_tc * sizeof(unsigned));
   memset(herolte_pos, 0xff, herolte_tc * sizeof(unsigned));

   mir_foreach_block(ctx, _blk) {''')
change('Midgard interference: live list', '../../panfrost/midgard/midgard_ra.c',
       '''      uint16_t *live =
         mem_dup(_blk->live_out, ctx->temp_count * sizeof(uint16_t));

      mir_foreach_instr_in_block_rev(blk, ins) {
         /* Mark all registers live after the instruction as
          * interfering with the destination */

         unsigned dest = ins->dest;

         if (dest < ctx->temp_count) {
            for (unsigned i = 0; i < ctx->temp_count; ++i) {
               if (live[i]) {
                  unsigned mask = mir_bytemask(ins);
                  lcra_add_node_interference(l, dest, mask, i, live[i]);
               }
            }
         }

         /* Add blend shader interference: blend shaders might
          * clobber r0-r3. */
         if (ins->compact_branch && ins->writeout) {
            for (unsigned i = 0; i < ctx->temp_count; ++i) {
               if (!live[i])
                  continue;

               for (unsigned j = 0; j < 4; j++) {
                  lcra_add_node_interference(l, ctx->temp_count + j, 0xFFFF, i,
                                             live[i]);
               }
            }
         }

         /* Update live_in */
         mir_liveness_ins_update(live, ins, ctx->temp_count);
      }

      free(live);
   }
}''',
       '''      /* HEROLTE: 64-bit scan of live_out into reused live/list/pos buffers */
      unsigned herolte_n = 0;
      const uint16_t *lo = _blk->live_out;
      unsigned i = 0;
      for (; i + 4 <= ctx->temp_count; i += 4) {
         uint64_t w;
         memcpy(&w, lo + i, 8);
         if (!w)
            continue;
         for (unsigned c = 0; c < 4; c++) {
            if (lo[i + c]) {
               live[i + c] = lo[i + c];
               herolte_pos[i + c] = herolte_n;
               herolte_list[herolte_n++] = i + c;
            }
         }
      }
      for (; i < ctx->temp_count; ++i) {
         if (lo[i]) {
            live[i] = lo[i];
            herolte_pos[i] = herolte_n;
            herolte_list[herolte_n++] = i;
         }
      }

      mir_foreach_instr_in_block_rev(blk, ins) {
         /* Mark all registers live after the instruction as
          * interfering with the destination */

         unsigned dest = ins->dest;

         if (dest < ctx->temp_count) {
            unsigned mask = mir_bytemask(ins);
            for (unsigned k = 0; k < herolte_n; ++k) {
               unsigned idx = herolte_list[k];
               lcra_add_node_interference(l, dest, mask, idx, live[idx]);
            }
         }

         /* Add blend shader interference: blend shaders might
          * clobber r0-r3. */
         if (ins->compact_branch && ins->writeout) {
            for (unsigned k = 0; k < herolte_n; ++k) {
               unsigned idx = herolte_list[k];
               for (unsigned j = 0; j < 4; j++) {
                  lcra_add_node_interference(l, ctx->temp_count + j, 0xFFFF, idx,
                                             live[idx]);
               }
            }
         }

         /* Update live_in */
         mir_liveness_ins_update(live, ins, ctx->temp_count);

         /* HEROLTE: what the update touched, back in step with the list */
         unsigned touched[1 + MIR_SRC_COUNT] = { ins->dest };
         for (unsigned s = 0; s < MIR_SRC_COUNT; s++)
            touched[1 + s] = ins->src[s];
         for (unsigned t = 0; t < 1 + MIR_SRC_COUNT; t++) {
            unsigned node = touched[t];
            if (node >= ctx->temp_count)
               continue;
            bool is = live[node] != 0, in = herolte_pos[node] != ~0u;
            if (is && !in) {
               herolte_pos[node] = herolte_n;
               herolte_list[herolte_n++] = node;
            } else if (!is && in) {
               unsigned last = herolte_list[--herolte_n];
               herolte_list[herolte_pos[node]] = last;
               herolte_pos[last] = herolte_pos[node];
               herolte_pos[node] = ~0u;
            }
         }
      }
      for (unsigned k = 0; k < herolte_n; k++) {
         unsigned node = herolte_list[k];
         live[node] = 0;
         herolte_pos[node] = ~0u;
      }
   }
   free(herolte_list);
   free(herolte_pos);
   free(live);
}''')

# 23. AIR's discard_fragment is NIR demote, which Midgard's emit_intrinsic does not know ("Unhandled intrinsic demote"
# three times in backboardd's main fragment shader, boot 26k7k: nothing emitted, the fragment kept). As ios-b1lte did
# for Bifrost (B1L-0091): emitted as Midgard's discard, which mir_analyze_helper_terminate keeps alive for derivatives.
change('Midgard demote as discard', '../../panfrost/midgard/midgard_compile.c',
       '''   case nir_intrinsic_terminate_if:
   case nir_intrinsic_terminate: {
      bool conditional = instr->intrinsic == nir_intrinsic_terminate_if;
''',
       '''   case nir_intrinsic_demote_if:   /* HEROLTE: AIR's discard_fragment */
   case nir_intrinsic_demote:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_terminate: {
      bool conditional = instr->intrinsic == nir_intrinsic_terminate_if ||
                         instr->intrinsic == nir_intrinsic_demote_if;
''')

# 24. [[point_coord]]: the frontend gives nir_load_point_coord, and Midgard (fs_point_is_sysval false before v6) reads
# it only as the PNTC input varying, as GL hands it over ("Unhandled intrinsic load_point_coord", boot 26k7k).
change('point coord as a varying: callback', 'air_metal.c',
       '''static void
finalize_for_gallium(nir_shader *nir, struct pipe_screen *screen, unsigned ubo_base)
{''',
       '''/* HEROLTE: [[point_coord]] as the PNTC input varying, for a screen that does not take it as a system value */
static bool
herolte_point_coord_varying(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   nir_variable **var = data;
   if (intr->intrinsic != nir_intrinsic_load_point_coord)
      return false;
   if (*var == NULL) {
      *var = nir_variable_create(b->shader, nir_var_shader_in, glsl_vec_type(2), "herolte_point_coord");
      (*var)->data.location = VARYING_SLOT_PNTC;
      (*var)->data.driver_location = b->shader->num_inputs++;
   }
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_load_var(b, *var));
   return true;
}

static void
finalize_for_gallium(nir_shader *nir, struct pipe_screen *screen, unsigned ubo_base)
{''')
change('point coord as a varying: pass', 'air_metal.c',
       '''            if (var->data.location == VARYING_SLOT_POS)
               var->data.driver_location = nir->num_inputs++;
      }
   }
''',
       '''            if (var->data.location == VARYING_SLOT_POS)
               var->data.driver_location = nir->num_inputs++;
      }
   }
   if (nir->info.stage == MESA_SHADER_FRAGMENT && !screen->caps.fs_point_is_sysval) {   /* HEROLTE */
      nir_variable *herolte_pc = NULL;
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, herolte_point_coord_varying, nir_metadata_control_flow,
               &herolte_pc);
   }
''')

# 31. mir_create_dependency_graph + schedule_block: upstream allocated last_read[node_count*16] and
# last_write[node_count*16] (15 MB x 3133 blocks = 48 GB of calloc/init/fini/free on A2Xghfc = 84 s on S7!).
# Remap only the temps actually referenced in this block to 0..local_n-1 (~500x smaller, bit-for-bit identical)
# and reuse the per-thread liveness scratch buffer across blocks.
replace_function('Midgard schedule: sparse dep graph', '../../panfrost/midgard/midgard_schedule.c',
                 'mir_create_dependency_graph(midgard_instruction **instructions, unsigned count,\n                            unsigned node_count)\n{',
                 '''static void
mir_create_dependency_graph(midgard_instruction **instructions, unsigned count,
                            unsigned node_count)
{
   static __thread uint32_t *herolte_map = NULL;
   static __thread unsigned herolte_map_cap = 0;
   if (node_count > herolte_map_cap) {
      unsigned ncap = MAX2(node_count, herolte_map_cap * 2);
      free(herolte_map);
      herolte_map = malloc(ncap * sizeof(uint32_t));
      memset(herolte_map, 0xff, ncap * sizeof(uint32_t));
      herolte_map_cap = ncap;
   }

   unsigned max_local = count * (1 + MIR_SRC_COUNT);
   uint32_t *used = malloc(MAX2(max_local, 1u) * sizeof(uint32_t));
   unsigned local_n = 0;

   for (unsigned i = 0; i < count; ++i) {
      unsigned dest = instructions[i]->dest;
      if (dest < node_count && herolte_map[dest] == ~0u) {
         herolte_map[dest] = local_n;
         used[local_n++] = dest;
      }
      mir_foreach_src(instructions[i], s) {
         unsigned src = instructions[i]->src[s];
         if (src < node_count && herolte_map[src] == ~0u) {
            herolte_map[src] = local_n;
            used[local_n++] = src;
         }
      }
   }

   size_t sz = (size_t)local_n * BYTE_COUNT;

   struct util_dynarray *last_read = sz ? calloc(sizeof(struct util_dynarray), sz) : NULL;
   struct util_dynarray *last_write = sz ? calloc(sizeof(struct util_dynarray), sz) : NULL;

   for (unsigned i = 0; i < sz; ++i) {
      util_dynarray_init(&last_read[i], NULL);
      util_dynarray_init(&last_write[i], NULL);
   }

   /* Initialize dependency graph */
   for (unsigned i = 0; i < count; ++i) {
      instructions[i]->dependents =
         calloc(BITSET_WORDS(count), sizeof(BITSET_WORD));

      instructions[i]->nr_dependencies = 0;
   }

   unsigned prev_ldst[3] = {~0, ~0, ~0};

   /* Populate dependency graph */
   for (signed i = count - 1; i >= 0; --i) {
      if (instructions[i]->compact_branch)
         continue;

      unsigned dest = instructions[i]->dest;
      unsigned mask = mir_bytemask(instructions[i]);

      mir_foreach_src((*instructions), s) {
         unsigned src = instructions[i]->src[s];

         if (src < node_count) {
            unsigned readmask =
               mir_bytemask_of_read_components(instructions[i], src);
            add_dependency(last_write, herolte_map[src], readmask, instructions, i);
         }
      }

      /* Create a list of dependencies for each type of load/store
       * instruction to prevent reordering. */
      if (instructions[i]->type == TAG_LOAD_STORE_4 &&
          load_store_opcode_props[instructions[i]->op].props & LDST_ADDRESS) {

         unsigned type = instructions[i]->load_store.arg_reg |
                         instructions[i]->load_store.arg_comp;

         unsigned idx;
         switch (type) {
         case LDST_SHARED:
            idx = 0;
            break;
         case LDST_SCRATCH:
            idx = 1;
            break;
         default:
            idx = 2;
            break;
         }

         unsigned prev = prev_ldst[idx];

         if (prev != ~0) {
            BITSET_WORD *dependents = instructions[prev]->dependents;

            /* Already have the dependency */
            if (BITSET_TEST(dependents, i))
               continue;

            BITSET_SET(dependents, i);
            instructions[i]->nr_dependencies++;
         }

         prev_ldst[idx] = i;
      }

      if (dest < node_count) {
         unsigned ld = herolte_map[dest];
         add_dependency(last_read, ld, mask, instructions, i);
         add_dependency(last_write, ld, mask, instructions, i);
         mark_access(last_write, ld, mask, i);
      }

      mir_foreach_src((*instructions), s) {
         unsigned src = instructions[i]->src[s];

         if (src < node_count) {
            unsigned readmask =
               mir_bytemask_of_read_components(instructions[i], src);
            mark_access(last_read, herolte_map[src], readmask, i);
         }
      }
   }

   /* If there is a branch, all instructions depend on it, as interblock
    * execution must be purely in-order */

   if (instructions[count - 1]->compact_branch) {
      BITSET_WORD *dependents = instructions[count - 1]->dependents;

      for (signed i = count - 2; i >= 0; --i) {
         if (BITSET_TEST(dependents, i))
            continue;

         BITSET_SET(dependents, i);
         instructions[i]->nr_dependencies++;
      }
   }

   /* Free the intermediate structures */
   for (unsigned i = 0; i < sz; ++i) {
      util_dynarray_fini(&last_read[i]);
      util_dynarray_fini(&last_write[i]);
   }

   free(last_read);
   free(last_write);
   for (unsigned i = 0; i < local_n; ++i)
      herolte_map[used[i]] = ~0u;
   free(used);
}
''')
change('Midgard schedule: reuse liveness buffer', '../../panfrost/midgard/midgard_schedule.c',
       '''   /* Allocate the worklist */
   size_t sz = BITSET_WORDS(len) * sizeof(BITSET_WORD);
   BITSET_WORD *worklist = calloc(sz, 1);
   uint16_t *liveness = calloc(node_count, 2);
   mir_initialize_worklist(worklist, instructions, len);''',
       '''   /* Allocate the worklist (HEROLTE: reuse liveness buffer across blocks) */
   size_t sz = BITSET_WORDS(len) * sizeof(BITSET_WORD);
   BITSET_WORD *worklist = calloc(sz, 1);
   static __thread uint16_t *herolte_sched_live = NULL;
   static __thread unsigned herolte_sched_cap = 0;
   if (node_count > herolte_sched_cap) {
      unsigned ncap = MAX2(node_count, herolte_sched_cap * 2);
      free(herolte_sched_live);
      herolte_sched_live = calloc(ncap, sizeof(uint16_t));
      herolte_sched_cap = ncap;
   }
   uint16_t *liveness = herolte_sched_live;
   mir_initialize_worklist(worklist, instructions, len);''')
change('Midgard schedule: clear liveness buffer', '../../panfrost/midgard/midgard_schedule.c',
       '''   free(instructions); /* Allocated by flatten_mir() */
   free(worklist);
   free(liveness);
}''',
       '''   for (unsigned i = 0; i < len; ++i) {
      if (instructions[i]->dest < node_count)
         liveness[instructions[i]->dest] = 0;
      mir_foreach_src(instructions[i], s) {
         if (instructions[i]->src[s] < node_count)
            liveness[instructions[i]->src[s]] = 0;
      }
   }
   free(instructions); /* Allocated by flatten_mir() */
   free(worklist);
}''')

print('air-herolte: ' + ', '.join(done))
